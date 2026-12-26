//! A tool call's arguments, from what the model wrote to the `input` clients read.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Map, Value};

use crate::Tool;

/// Mends the arguments of a reply's calls: the SDKs parse `input` while it streams and give up
/// on the whole message when it is not JSON, and agents check it against the tool's schema.
#[derive(Clone, Debug, Default)]
pub struct Arguments {
    /// Each tool's schema, as the client wrote it.
    schemas: Arc<HashMap<String, String>>,
    tool: String,
    /// Whether the open call's arguments are an object; `None` until they start.
    object: Option<bool>,
    in_string: bool,
    /// A backslash in a string and what follows it, until it is an escape or cannot become one.
    held: String,
}

/// `None`: nothing but white space yet.
pub(crate) fn is_object(json: &str) -> Option<bool> {
    json.trim_start().chars().next().map(|c| c == '{')
}

impl Arguments {
    pub fn new(tools: &[Tool]) -> Self {
        let schemas = tools.iter().map(|t| (t.name.clone(), t.schema.clone()));
        Self {
            schemas: Arc::new(schemas.collect()),
            ..Self::default()
        }
    }

    pub(crate) fn start(&mut self, tool: &str) {
        self.tool = tool.to_owned();
        self.object = None;
        self.in_string = false;
        self.held.clear();
    }

    /// The next piece of the open call's arguments. A model may write `null` or a bare string;
    /// `input` is always an object, and clients send it back as they got it, so nothing of
    /// those goes out.
    pub(crate) fn piece<'a>(&mut self, json: &'a str) -> Option<Cow<'a, str>> {
        let first = self.object.is_none();
        self.object = self.object.or_else(|| is_object(json));
        if self.object != Some(true) {
            return None;
        }
        let json = self.escape(json);
        // The dialects without JSON types (`<parameter=…>`) are read whole, so they come whole.
        let typed = first.then(|| self.typed(&json)).flatten();
        Some(typed.map_or(json, Cow::Owned)).filter(|json| !json.is_empty())
    }

    /// Models write real line breaks and lone backslashes (a path, a regular expression) inside
    /// strings, which JSON does not allow.
    fn escape<'a>(&mut self, json: &'a str) -> Cow<'a, str> {
        if self.held.is_empty() && !json.contains(|c| c == '\\' || c < ' ') {
            self.in_string ^= json.matches('"').count() % 2 == 1;
            return json.into();
        }
        let mut out = String::with_capacity(json.len() + 8);
        for c in json.chars() {
            if !self.held.is_empty() {
                self.held.push(c);
                let done = match (self.held.len(), c) {
                    (2, '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't') => true,
                    (2, 'u') => continue,
                    (3.., c) if c.is_ascii_hexdigit() && self.held.len() < 6 => continue,
                    (6, c) => c.is_ascii_hexdigit(),
                    _ => false,
                };
                if done {
                    out.push_str(&self.held);
                    self.held.clear();
                    continue;
                }
                // No escape after all: the backslash stands for itself.
                self.held.pop();
                out.push('\\');
                out.push_str(&self.held);
                self.held.clear();
            }
            match c {
                '\\' if self.in_string => self.held.push(c),
                c if c < ' ' && self.in_string => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => {
                    self.in_string ^= c == '"';
                    out.push(c);
                }
            }
        }
        out.into()
    }

    /// A whole arguments object with each string that the schema wants as another type read as
    /// that type. `None`: nothing to change.
    fn typed(&self, json: &str) -> Option<String> {
        if !json.trim_end().ends_with('}') {
            return None;
        }
        let mut input: Map<String, Value> = serde_json::from_str(json).ok()?;
        if !input.values().any(Value::is_string) {
            return None;
        }
        let schema: Value = serde_json::from_str(self.schemas.get(&self.tool)?).ok()?;
        let properties = schema.get("properties")?;
        let mut changed = false;
        for (name, value) in &mut input {
            let Value::String(text) = &*value else {
                continue;
            };
            let Some(property) = properties.get(name) else {
                continue;
            };
            // A few `$ref`s can stand for a schema of any size.
            let mut steps = 100;
            if let Some(read) = read_as(text, |t| allows(&schema, property, t, &mut steps)) {
                *value = read;
                changed = true;
            }
        }
        changed.then(|| Value::Object(input).to_string())
    }
}

/// The arguments of the `<tool_call>` block `block`, which is not JSON, when it is in the
/// `<function=…>` form, with each value as the model wrote it: that form puts a value on lines of its own, and only the
/// line breaks around it are not the value's. The chat endpoint's parser trims more, which
/// spoils an edit that starts with an indent.
pub fn exact_arguments(block: &str) -> Option<String> {
    let (_, call) = block.split_once("<function=")?;
    let (name, mut rest) = call.split_once('>')?;
    if name.trim().is_empty() {
        return None;
    }
    let mut input = Map::new();
    while let Some((_, parameter)) = rest.split_once("<parameter=") {
        let Some((name, value)) = parameter.split_once('>') else {
            break;
        };
        let Some((value, after)) = value.split_once("</parameter>") else {
            break;
        };
        let value = match value.strip_prefix('\n') {
            Some(lines) => lines.strip_suffix('\n').unwrap_or(lines),
            None => value.trim(),
        };
        if !name.trim().is_empty() {
            input.insert(name.trim().to_owned(), value.into());
        }
        rest = after;
    }
    Some(Value::Object(input).to_string())
}

/// Whether `schema` allows the JSON type `wanted`; `None` when it does not say, or not within
/// `steps`.
fn allows(root: &Value, schema: &Value, wanted: &str, steps: &mut usize) -> Option<bool> {
    *steps = steps.checked_sub(1)?;
    if let Some(to) = schema.get("$ref") {
        let to = root.pointer(to.as_str()?.strip_prefix('#')?)?;
        return allows(root, to, wanted, steps);
    }
    if let Some(of) = schema.get("anyOf").or_else(|| schema.get("oneOf")) {
        let mut any = false;
        for schema in of.as_array()? {
            any |= allows(root, schema, wanted, steps)?;
        }
        return Some(any);
    }
    match schema.get("type")? {
        Value::Array(types) => {
            *steps = steps.checked_sub(types.len())?;
            Some(types.iter().any(|t| t == wanted))
        }
        one => Some(one.as_str()? == wanted),
    }
}

fn read_as(text: &str, mut allowed: impl FnMut(&str) -> Option<bool>) -> Option<Value> {
    if allowed("string")? {
        return None;
    }
    let text = text.trim();
    let value = serde_json::from_str(text).ok().or_else(|| {
        // How Python templates write them.
        Some(match text {
            "True" => Value::Bool(true),
            "False" => Value::Bool(false),
            "None" => Value::Null,
            _ => return None,
        })
    })?;
    let fits = match &value {
        Value::Null => allowed("null")?,
        Value::Bool(_) => allowed("boolean")?,
        Value::Number(n) => allowed("number")? || (!n.is_f64() && allowed("integer")?),
        Value::String(_) => false,
        Value::Array(_) => allowed("array")?,
        Value::Object(_) => allowed("object")?,
    };
    fits.then_some(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arguments(schema: &str) -> Arguments {
        let mut a = Arguments::new(&[Tool {
            name: "t".into(),
            description: None,
            schema: schema.into(),
        }]);
        a.start("t");
        a
    }

    #[test]
    fn strings_become_valid_json_wherever_the_pieces_split() {
        let raw = "{\n \"a\": \"x\ny\\\"\t\\\\\", \"b\\\n\": \"\\d+\\é\\u00e9\", \"p\": \"C:\\users\\u12\\\n\\u\"\n}";
        let want: Value = serde_json::from_str(
            r#"{"a": "x\ny\"\t\\", "b\\\n": "\\d+\\éé", "p": "C:\\users\\u12\\\n\\u"}"#,
        )
        .unwrap();
        for size in 1..=raw.len() {
            let mut a = arguments("{}");
            let mut out = String::new();
            let chars: Vec<char> = raw.chars().collect();
            for piece in chars.chunks(size) {
                let piece: String = piece.iter().collect();
                out.push_str(&a.piece(&piece).unwrap_or_default());
            }
            assert_eq!(serde_json::from_str::<Value>(&out).unwrap(), want, "{out}");
        }
    }

    #[test]
    fn strings_become_the_type_the_schema_wants() {
        let schema = r##"{"type":"object","$defs":{"Item":{"type":"object"},"Me":{"$ref":"#/$defs/Me"}},
            "properties":{
            "i":{"type":"integer"}, "f":{"type":["number","null"]}, "b":{"type":"boolean"},
            "l":{"type":"array"}, "o":{"$ref":"#/$defs/Item"},
            "n":{"anyOf":[{"type":"integer"},{"type":"null"}]},
            "s":{"type":"string"}, "either":{"type":["integer","string"]},
            "any":{}, "me":{"$ref":"#/$defs/Me"}, "bad":{"type":"integer"}, "half":{"type":"integer"}
        }}"##;
        let sent = r#"{"i":"120","f":"1.5","b":"True","l":"[{\"q\":1}]","o":"{\"a\":2}","n":"null",
            "s":"120","either":"7","any":"7","me":"7","bad":"many","half":"1.5","new":"7"}"#;
        let got = arguments(schema).piece(sent).unwrap().into_owned();
        let want = serde_json::json!({
            "i":120,"f":1.5,"b":true,"l":[{"q":1}],"o":{"a":2},"n":null,
            "s":"120","either":"7","any":"7","me":"7","bad":"many","half":"1.5","new":"7"
        });
        assert_eq!(serde_json::from_str::<Value>(&got).unwrap(), want);
    }

    #[test]
    fn a_function_block_keeps_the_white_space_of_its_values() {
        let block = "<tool_call>\n<function=Edit>\n<parameter=old>\n    a\n\n</parameter>\n\
            <parameter=new>\n\n\tb\n</parameter>\n<parameter= path > /x </parameter>\n\
            <parameter=empty>\n</parameter>\n</function>\n</tool_call>";
        let got: Value = serde_json::from_str(&exact_arguments(block).unwrap()).unwrap();
        let want = serde_json::json!({"old": "    a\n", "new": "\n\tb", "path": "/x", "empty": ""});
        assert_eq!(got, want);
        let other =
            "<tool_call>t<arg_key>a</arg_key><arg_value> <function=> </arg_value></tool_call>";
        assert_eq!(exact_arguments(other), None);
    }

    #[test]
    fn arguments_that_fit_go_out_as_written() {
        let schema = r#"{"properties":{"z":{"type":"integer"},"a":{"type":"string"}}}"#;
        let sent = r#"{"z": 1,  "a": "2"}"#;
        let mut a = arguments(schema);
        assert!(matches!(a.piece(sent), Some(Cow::Borrowed(s)) if s == sent));
        a.start("not offered");
        assert_eq!(a.piece(r#"{"z":"1"}"#).unwrap(), r#"{"z":"1"}"#);
    }

    #[test]
    fn a_schema_that_unfolds_without_end_is_given_up_on() {
        let refs =
            |to: &str| serde_json::json!({"anyOf": vec![serde_json::json!({"$ref": to}); 100]});
        let schema = serde_json::json!({
            "$defs": {
                "a": refs("#/$defs/b"), "b": refs("#/$defs/c"), "c": refs("#/$defs/d"),
                "d": {"type": "integer"},
            },
            "properties": {"x": {"$ref": "#/$defs/a"}, "y": {"type": "integer"}},
        });
        let sent = r#"{"x":"1"}"#;
        assert_eq!(arguments(&schema.to_string()).piece(sent).unwrap(), sent);
    }
}
