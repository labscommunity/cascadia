//! A tool call's arguments, from what the model wrote to the `input` clients read.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use serde_json::value::RawValue;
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
    /// A comma outside strings and the white space after it, until something follows them.
    comma: String,
    /// A bare word outside strings, until it ends.
    word: String,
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
        self.comma.clear();
        self.word.clear();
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
        let json = self.mend(json);
        // The dialects without JSON types (`<parameter=…>`) are read whole, so they come whole.
        let typed = first.then(|| self.typed(&json)).flatten();
        Some(typed.map_or(json, Cow::Owned)).filter(|json| !json.is_empty())
    }

    /// Models write real line breaks and lone backslashes (a path, a regular expression) inside
    /// strings, Python's `True`, `False` and `None` outside them, and a comma after the last
    /// value. JSON allows none of these.
    fn mend<'a>(&mut self, json: &'a str) -> Cow<'a, str> {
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
                c if self.in_string => {
                    self.in_string = c != '"';
                    out.push(c);
                }
                c => self.outside(c, &mut out),
            }
        }
        if out == json {
            return json.into();
        }
        out.into()
    }

    fn outside(&mut self, c: char, out: &mut String) {
        if !self.comma.is_empty() {
            if c.is_ascii_whitespace() {
                self.comma.push(c);
                return;
            }
            let last = matches!(c, '}' | ']');
            out.push_str(&self.comma[usize::from(last)..]);
            self.comma.clear();
        }
        if c.is_ascii_alphabetic() {
            self.word.push(c);
            return;
        }
        out.push_str(match self.word.as_str() {
            "True" => "true",
            "False" => "false",
            "None" => "null",
            word => word,
        });
        self.word.clear();
        if c == ',' {
            self.comma.push(c);
            return;
        }
        self.in_string = c == '"';
        out.push(c);
    }

    /// A whole arguments object with each value as the type the schema wants: a string read as
    /// another type, or another type as the text it was written as. `None`: nothing to change.
    fn typed(&self, json: &str) -> Option<String> {
        if !json.trim_end().ends_with('}') {
            return None;
        }
        let written: HashMap<String, &RawValue> = serde_json::from_str(json).ok()?;
        let mut written: Vec<_> = written.iter().map(|(n, raw)| (n, raw.get())).collect();
        written.sort_by_key(|(_, raw)| raw.as_ptr());
        let schema: Value = serde_json::from_str(self.schemas.get(&self.tool)?).ok()?;
        let properties = schema.get("properties")?;
        let mut changed = false;
        let input = written.into_iter().map(|(name, raw)| {
            // A few `$ref`s can stand for a schema of any size.
            let mut steps = 100;
            let mut allowed = |t: &str| allows(&schema, properties.get(name)?, t, &mut steps);
            // An error is a number too large to read, or half an escaped emoji.
            let read = match serde_json::from_str(raw) {
                Ok(Value::String(text)) => read_as(&text, allowed),
                Ok(Value::Null) => None,
                Err(_) if raw.starts_with('"') => None,
                _ if TYPES.iter().all(|t| allowed(t) == Some(*t == "string")) => {
                    Some(Value::from(raw).to_string())
                }
                _ => None,
            };
            changed |= read.is_some();
            (name, read.map_or(raw.into(), Cow::from))
        });
        let input = object(input);
        changed.then_some(input)
    }
}

const TYPES: [&str; 6] = ["string", "number", "integer", "boolean", "array", "object"];

/// The arguments of the `<tool_call>` block `block`, which is not JSON, with each value as the
/// model wrote it. The chat endpoint's parser trims them, which spoils an edit that starts with
/// an indent, and reads one that looks like JSON as JSON, which spoils a JSON file's text.
/// [`Arguments`] turns those the schema wants as another type into it.
pub fn exact_arguments(block: &str) -> Option<String> {
    function_arguments(block).or_else(|| pair_arguments(block))
}

/// `name<arg_key>…</arg_key><arg_value>…</arg_value>`, how GLM writes a call: strings as they
/// are, anything else as JSON. That goes out as written, so [`Arguments`] can still take it for
/// text where the schema wants a string.
fn pair_arguments(block: &str) -> Option<String> {
    let mut input: Vec<(String, String)> = Vec::new();
    let (_, mut rest) = block.split_once("<arg_key>")?;
    loop {
        let (name, value) = rest.split_once("</arg_key>")?;
        let (_, value) = value.split_once("<arg_value>")?;
        let (value, after) = value.split_once("</arg_value>")?;
        let is_json = value.trim() == value
            && !value.starts_with('"')
            // Its `null` goes out as text, which `read_as` takes for one where the schema has it.
            && serde_json::from_str::<Value>(value).is_ok_and(|v| !v.is_null());
        let value = match is_json {
            true => value.to_owned(),
            false => Value::from(value).to_string(),
        };
        let name = name.trim();
        if !name.is_empty() {
            input.push((name.to_owned(), value));
        }
        match after.split_once("<arg_key>") {
            Some((_, next)) => rest = next,
            None => break,
        }
    }
    Some(object(input.iter().map(|(n, v)| (n, v.into()))))
}

/// The object of these names and values, which are JSON and stay as written.
fn object<'a>(pairs: impl Iterator<Item = (&'a String, Cow<'a, str>)>) -> String {
    let pairs = pairs.map(|(name, value)| format!("{}:{value}", Value::from(name.as_str())));
    format!("{{{}}}", pairs.collect::<Vec<_>>().join(","))
}

/// `<function=name><parameter=…>…</parameter></function>`: a value is on lines of its own, and
/// only the line breaks around it are not the value's.
fn function_arguments(block: &str) -> Option<String> {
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
    let Some(types) = schema.get("type") else {
        // How pydantic wraps a reference that has a description.
        let [one] = schema.get("allOf")?.as_array()?.as_slice() else {
            return None;
        };
        return allows(root, one, wanted, steps);
    };
    match types {
        Value::Array(types) => {
            *steps = steps.checked_sub(types.len())?;
            Some(types.iter().any(|t| t == wanted))
        }
        one => Some(one.as_str()? == wanted),
    }
}

fn read_as(text: &str, mut allowed: impl FnMut(&str) -> Option<bool>) -> Option<String> {
    let text = text.trim();
    if text == "null" && allowed("null") == Some(true) {
        return Some(text.into());
    }
    if allowed("string")? {
        return None;
    }
    // The line break ends a last word.
    let text = format!("{text}\n");
    let text = Arguments::default().mend(&text).trim_end().to_owned();
    let value = serde_json::from_str(&text).ok()?;
    let fits = match &value {
        Value::Null => allowed("null")?,
        Value::Bool(_) => allowed("boolean")?,
        Value::Number(n) => allowed("number")? || (!n.is_f64() && allowed("integer")?),
        Value::String(_) => false,
        Value::Array(_) => allowed("array")?,
        Value::Object(_) => allowed("object")?,
    };
    fits.then_some(text)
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
            "any":{}, "one":{"allOf":[{"$ref":"#/$defs/Item"}]}, "me":{"$ref":"#/$defs/Me"}, "bad":{"type":"integer"}, "half":{"type":"integer"}
        }}"##;
        let sent = r#"{"i":"120","f":"1.5","b":"True","l":"[{\"q\":1}]","o":"{\"a\":2}","n":"null",
            "s":"120","either":"7","any":"7","one":"{}","me":"7","bad":"many","half":"1.5","new":"7","n2":7}"#;
        let got = arguments(schema).piece(sent).unwrap().into_owned();
        let want = serde_json::json!({
            "i":120,"f":1.5,"b":true,"l":[{"q":1}],"o":{"a":2},"n":null,
            "s":"120","either":"7","any":"7","one":{},"me":"7","bad":"many","half":"1.5","new":"7","n2":7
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
    }

    #[test]
    fn a_glm_block_keeps_its_values_and_the_schema_types_them() {
        let block =
            "<tool_call>Write<arg_key>content</arg_key>\n<arg_value>  {\"a\": 1}\n</arg_value>\n\
            <arg_key> n </arg_key><arg_value>42</arg_value><arg_key>old</arg_key>\
            <arg_value>42 <function=> </arg_value></tool_call>";
        let schema = r#"{"properties":{"content":{"type":"string"},"n":{"type":"integer"},
            "old":{"type":"string"}}}"#;
        let exact = exact_arguments(block).unwrap();
        let got = arguments(schema).piece(&exact).unwrap().into_owned();
        let want =
            serde_json::json!({"content": "  {\"a\": 1}\n", "n": 42, "old": "42 <function=> "});
        assert_eq!(serde_json::from_str::<Value>(&got).unwrap(), want);

        let schema = r##"{"$defs":{"O":{"type":"object"}},"properties":{
            "null":{"anyOf":[{"type":"string"},{"type":"null"}]},"list":{"type":["string","array"]},
            "any":{},"ref":{"allOf":[{"$ref":"#/$defs/O"}]},"whole":{"type":"integer"},
            "word":{"type":"string"},"hash":{"type":"string"},
            "five":{"type":"integer","allOf":[{"minimum":1}]},"flag":{"type":"boolean"},"text":{"type":["string","null"]},"quoted":{"type":"string"}}}"##;
        let block: String = [
            ("null", "null"),
            ("list", r#"["a", "b"]"#),
            ("any", r#"{"x": 1}"#),
            ("ref", r#"{"x": 1}"#),
            ("whole", "3.0"),
            ("flag", "True"),
            ("text", r#"{"x":  1}"#),
            ("quoted", r#""q""#),
            ("new", "7"),
            ("word", "null"),
            ("hash", "12e4567"),
            ("five", "5"),
        ]
        .map(|(k, v)| format!("<arg_key>{k}</arg_key><arg_value>{v}</arg_value>"))
        .concat();
        let exact = exact_arguments(&format!("f{block}")).unwrap();
        let got = arguments(schema).piece(&exact).unwrap().into_owned();
        let want = serde_json::json!({
            "null": null, "list": ["a", "b"], "any": {"x": 1}, "ref": {"x": 1}, "whole": 3.0,
            "flag": true, "text": "{\"x\":  1}", "quoted": "\"q\"", "new": 7,
            "word": "null", "hash": "12e4567", "five": 5,
        });
        assert_eq!(serde_json::from_str::<Value>(&got).unwrap(), want);
        for other in ["now", "f<arg_key>a</arg_key><arg_value>cut"] {
            assert_eq!(exact_arguments(other), None);
        }
    }

    #[test]
    fn what_python_allows_becomes_json_wherever_the_pieces_split() {
        let raw = r#"{"a": True, "b": [None, False , ], "c": "True, ]", "d": 1e5, "e": {"f": true,},
            }"#;
        let want = serde_json::json!({
            "a": true, "b": [null, false], "c": "True, ]", "d": 1e5, "e": {"f": true},
        });
        for size in 1..=raw.len() {
            let mut a = arguments("{}");
            let chars: Vec<char> = raw.chars().collect();
            let pieces = chars.chunks(size).map(|p| p.iter().collect::<String>());
            let out: String = pieces
                .filter_map(|p| a.piece(&p).map(Cow::into_owned))
                .collect();
            assert_eq!(serde_json::from_str::<Value>(&out).unwrap(), want, "{out}");
        }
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
    fn typing_one_value_leaves_the_others_as_written() {
        let schema = r#"{"properties":{"n":{"type":"integer"},"s":{"type":"string"},
            "word":{"enum":["null","x"]},"list":{"type":"array"},"free":{},"half":{"type":"string"}}}"#;
        let sent = r#"{"z":123456789012345678901234567890,"n":"5","s":12e4567,"a":1.10,
            "word":"null","free":"null","half":"\ud83d","list":"[True, 1234567890123456789012, {\"old\":\"a\nb\",},]"}"#;
        assert_eq!(
            arguments(schema).piece(sent).unwrap(),
            r#"{"z":123456789012345678901234567890,"n":5,"s":"12e4567","a":1.10,"#.to_owned()
                + r#""word":"null","free":"null","half":"\ud83d","list":[true, 1234567890123456789012, {"old":"a\u000ab"}]}"#
        );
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
