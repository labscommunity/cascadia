//! `GET /v1/models` and `/v1/models/{id}` in Anthropic's shape.

use serde_json::{json, Value};

use crate::ApiError;

/// What a served model can do, read from the engine that serves it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Capabilities {
    pub thinking: bool,
    /// The chat template reads an effort level.
    pub effort: bool,
    pub json_schema: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Model {
    pub id: String,
    pub display_name: String,
    /// RFC 3339; the epoch when unknown.
    pub created_at: String,
    /// The context window in tokens, when known.
    pub window: Option<u32>,
    pub capabilities: Capabilities,
}

/// The parameters of `GET /v1/models`.
#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(from = "Vec<(String, String)>")]
pub struct ListQuery {
    pub limit: Option<String>,
    pub after_id: Option<String>,
    pub before_id: Option<String>,
    /// The `lifecycle[]` values; none: every model.
    pub lifecycle: Vec<String>,
}

impl From<Vec<(String, String)>> for ListQuery {
    fn from(pairs: Vec<(String, String)>) -> Self {
        let mut query = Self::default();
        for (name, value) in pairs {
            match name.as_str() {
                "limit" => query.limit = Some(value),
                "after_id" => query.after_id = Some(value),
                "before_id" => query.before_id = Some(value),
                "lifecycle[]" | "lifecycle" => query.lifecycle.push(value),
                _ => {}
            }
        }
        query
    }
}

pub fn model_info(m: &Model) -> Value {
    let yes = |supported: bool| json!({ "supported": supported });
    let c = m.capabilities;
    json!({
        "type": "model",
        "id": m.id,
        "display_name": m.display_name,
        "created_at": m.created_at,
        "lifecycle": "active",
        "line": null,
        "deprecated_at": null,
        "retires_at": null,
        "max_input_tokens": m.window,
        "max_tokens": m.window,
        "capabilities": {
            "async_tools": yes(false),
            "batch": yes(false),
            "citations": yes(false),
            "code_execution": yes(false),
            "context_management": {"supported": false},
            "effort": {
                "supported": c.effort,
                "low": yes(c.effort),
                "medium": yes(c.effort),
                "high": yes(c.effort),
                "xhigh": yes(c.effort),
                "max": yes(c.effort),
            },
            "image_input": yes(false),
            "pdf_input": yes(false),
            "server_tools": {
                "supported": false,
                "web_search": yes(false),
                "code_execution": yes(false),
            },
            "structured_outputs": yes(c.json_schema),
            "thinking": {
                "supported": c.thinking,
                "types": {
                    "adaptive": yes(c.thinking),
                    "enabled": yes(c.thinking),
                    "disabled": yes(true),
                    "between_tools": yes(false),
                },
            },
        },
    })
}

pub fn model_list(models: &[Model], query: &ListQuery) -> Result<Value, ApiError> {
    let limit = match query.limit.as_deref() {
        None => 20,
        Some(s) => s
            .parse()
            .ok()
            .filter(|n| (1..=1000).contains(n))
            .ok_or_else(|| ApiError::field("limit", "Input should be from 1 to 1000"))?,
    };
    let at = |name: &str, id: &str| {
        models
            .iter()
            .position(|m| m.id == id)
            .ok_or_else(|| ApiError::field(name, format!("no model has the id `{id}`")))
    };
    let (page, has_more) = match (&query.after_id, &query.before_id) {
        (Some(_), Some(_)) => {
            return Err(ApiError::field(
                "before_id",
                "cannot be sent together with `after_id`",
            ))
        }
        (None, Some(id)) => {
            let end = at("before_id", id)?;
            let start = end.saturating_sub(limit);
            (&models[start..end], start > 0)
        }
        (after, None) => {
            let start = after
                .as_deref()
                .map_or(Ok(0), |id| at("after_id", id).map(|i| i + 1))?;
            let end = (start + limit).min(models.len());
            (&models[start..end], end < models.len())
        }
    };
    // Every served model is active.
    let asked = query.lifecycle.is_empty() || query.lifecycle.iter().any(|l| l == "active");
    let (page, has_more) = if asked {
        (page, has_more)
    } else {
        (&[][..], false)
    };
    Ok(json!({
        "data": page.iter().map(model_info).collect::<Vec<_>>(),
        "first_id": page.first().map(|m| &m.id),
        "last_id": page.last().map(|m| &m.id),
        "has_more": has_more,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn models(n: usize) -> Vec<Model> {
        (0..n)
            .map(|i| Model {
                id: format!("m{i}"),
                display_name: format!("m{i}"),
                created_at: "1970-01-01T00:00:00Z".into(),
                window: Some(4096),
                capabilities: Capabilities::default(),
            })
            .collect()
    }

    fn ids(v: &Value) -> Vec<&str> {
        v["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap())
            .collect()
    }

    #[test]
    fn pages_walk_the_whole_list_both_ways() {
        let all = models(5);
        let page = |limit: &str, after: Option<&str>, before: Option<&str>| {
            model_list(
                &all,
                &ListQuery {
                    limit: Some(limit.into()),
                    after_id: after.map(Into::into),
                    before_id: before.map(Into::into),
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let first = page("2", None, None);
        assert_eq!(ids(&first), ["m0", "m1"]);
        assert_eq!(first["has_more"], true);
        assert_eq!(first["last_id"], "m1");
        let last = page("2", Some("m3"), None);
        assert_eq!(ids(&last), ["m4"]);
        assert_eq!(last["has_more"], false);
        let back = page("2", None, Some("m3"));
        assert_eq!(ids(&back), ["m1", "m2"]);
        assert_eq!(back["has_more"], true);
    }

    #[test]
    fn the_lifecycle_filter_leaves_out_what_was_not_asked_for() {
        let listed = |values: &[&str]| {
            let pairs = values.iter().map(|v| ("lifecycle[]".into(), (*v).into()));
            let query = ListQuery::from(pairs.collect::<Vec<_>>());
            ids(&model_list(&models(2), &query).unwrap()).len()
        };
        assert_eq!(listed(&[]), 2);
        assert_eq!(listed(&["deprecated", "active"]), 2);
        assert_eq!(listed(&["deprecated"]), 0);
    }

    #[test]
    fn an_empty_list_has_null_ids_and_a_bad_page_is_refused() {
        let v = model_list(&[], &ListQuery::default()).unwrap();
        assert_eq!(v["first_id"], Value::Null);
        for limit in ["0", "1001", "x"] {
            let q = ListQuery {
                limit: Some(limit.into()),
                ..Default::default()
            };
            assert_eq!(model_list(&models(1), &q).unwrap_err().status, 400);
        }
        let q = ListQuery {
            after_id: Some("nope".into()),
            ..Default::default()
        };
        assert!(model_list(&models(1), &q)
            .unwrap_err()
            .message
            .starts_with("after_id"));
    }
}
