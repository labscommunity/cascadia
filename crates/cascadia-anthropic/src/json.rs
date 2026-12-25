//! Reading a JSON body field by field, so an error names the field's path and
//! nested JSON (`input`, `input_schema`) keeps the client's own text and key
//! order.

use std::collections::HashMap;

use serde::Deserialize;
use serde_json::value::RawValue;

use crate::ApiError;

type Result<T> = std::result::Result<T, ApiError>;

/// A JSON object whose fields are taken one by one; [`Obj::finish`] refuses
/// what is left.
pub(crate) struct Obj<'a> {
    path: String,
    fields: HashMap<String, &'a RawValue>,
}

pub(crate) fn child(path: &str, name: impl std::fmt::Display) -> String {
    if path.is_empty() {
        name.to_string()
    } else {
        format!("{path}.{name}")
    }
}

fn read<'a, T: Deserialize<'a>>(raw: &'a RawValue, path: &str, what: &str) -> Result<T> {
    serde_json::from_str(raw.get())
        .map_err(|_| ApiError::field(path, format!("Input should be a valid {what}")))
}

pub(crate) fn string(raw: &RawValue, path: &str) -> Result<String> {
    read(raw, path, "string")
}

pub(crate) fn list<'a>(raw: &'a RawValue, path: &str) -> Result<Vec<&'a RawValue>> {
    read(raw, path, "list")
}

/// A whole JSON object kept as the client wrote it. A `RawValue` is only
/// skimmed: this also refuses what no JSON reader takes (a lone surrogate,
/// nesting too deep), which would turn into an empty value further on.
pub(crate) fn object<'a>(raw: &'a RawValue, path: &str) -> Result<&'a str> {
    let _: serde_json::Map<String, serde_json::Value> = read(raw, path, "dictionary")?;
    Ok(raw.get())
}

pub(crate) fn is_string(raw: &RawValue) -> bool {
    raw.get().starts_with('"')
}

impl<'a> Obj<'a> {
    pub(crate) fn root(text: &'a str) -> Result<Self> {
        let fields = serde_json::from_str(text).map_err(|e| {
            ApiError::new(
                400,
                format!("The request body is not a valid JSON object: {e}"),
            )
        })?;
        Ok(Self {
            path: String::new(),
            fields,
        })
    }

    pub(crate) fn new(raw: &'a RawValue, path: impl Into<String>) -> Result<Self> {
        let path = path.into();
        let fields = read(raw, &path, "dictionary")?;
        Ok(Self { path, fields })
    }

    /// Later errors name `<path>.<tag>.<field>`, as Anthropic's do for a union.
    pub(crate) fn tagged(mut self, tag: &str) -> Self {
        self.path = child(&self.path, tag);
        self
    }

    pub(crate) fn at(&self, name: &str) -> String {
        child(&self.path, name)
    }

    /// The field, `None` when it is absent or `null`.
    pub(crate) fn take(&mut self, name: &str) -> Option<&'a RawValue> {
        self.fields.remove(name).filter(|v| v.get() != "null")
    }

    pub(crate) fn require(&mut self, name: &str) -> Result<&'a RawValue> {
        self.take(name)
            .ok_or_else(|| ApiError::field(self.at(name), "Field required"))
    }

    pub(crate) fn string(&mut self, name: &str) -> Result<Option<String>> {
        let at = self.at(name);
        self.take(name).map(|v| string(v, &at)).transpose()
    }

    pub(crate) fn require_string(&mut self, name: &str) -> Result<String> {
        string(self.require(name)?, &self.at(name))
    }

    pub(crate) fn bool(&mut self, name: &str) -> Result<bool> {
        let at = self.at(name);
        self.take(name)
            .map_or(Ok(false), |v| read(v, &at, "boolean"))
    }

    pub(crate) fn uint(&mut self, name: &str) -> Result<Option<u64>> {
        let at = self.at(name);
        self.take(name)
            .map(|v| read(v, &at, "integer greater than or equal to 0"))
            .transpose()
    }

    /// A number from 0 to 1.
    pub(crate) fn unit(&mut self, name: &str) -> Result<Option<f32>> {
        let at = self.at(name);
        let Some(raw) = self.take(name) else {
            return Ok(None);
        };
        let n: f64 = read(raw, &at, "number")?;
        if n > 1.0 {
            return Err(ApiError::field(
                at,
                "Input should be less than or equal to 1",
            ));
        }
        if n < 0.0 {
            return Err(ApiError::field(
                at,
                "Input should be greater than or equal to 0",
            ));
        }
        Ok(Some(n as f32))
    }

    pub(crate) fn object(&mut self, name: &str) -> Result<Option<Obj<'a>>> {
        let at = self.at(name);
        self.take(name).map(|v| Obj::new(v, at)).transpose()
    }

    /// Fields that change nothing in the reply.
    pub(crate) fn ignore(&mut self, names: &[&str]) {
        for name in names {
            self.fields.remove(*name);
        }
    }

    /// Refuses the first field (by name) nothing has taken. A `null` one is unset.
    pub(crate) fn finish(self) -> Result<()> {
        let left = self
            .fields
            .iter()
            .filter(|(_, v)| v.get() != "null")
            .map(|(k, _)| k)
            .min();
        match left {
            Some(name) => Err(ApiError::extra_input(child(&self.path, name))),
            None => Ok(()),
        }
    }
}
