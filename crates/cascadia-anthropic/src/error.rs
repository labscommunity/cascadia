use serde_json::json;

/// An error in Anthropic's shape: `{"type":"error","error":{"type","message"},"request_id"}`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApiError {
    pub status: u16,
    pub message: String,
    /// `error.details.error_code`, which the SDKs act on.
    pub code: Option<&'static str>,
}

impl ApiError {
    pub fn new(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            code: None,
        }
    }

    /// 400 `<path>: <problem>`, the form every field error takes.
    pub fn field(path: impl AsRef<str>, problem: impl AsRef<str>) -> Self {
        Self::new(400, format!("{}: {}", path.as_ref(), problem.as_ref()))
    }

    /// The text Claude Code recognises to drop a field and send the request again.
    pub fn extra_input(path: impl AsRef<str>) -> Self {
        Self::field(path, "Extra inputs are not permitted")
    }

    /// A conversation held on the server. The SDKs' tool runners always ask for
    /// one, and go on without it on this code.
    pub fn no_threads() -> Self {
        Self {
            code: Some("thread_unsupported_request"),
            ..Self::extra_input("thread")
        }
    }

    pub fn model_not_found(model: &str) -> Self {
        Self::new(404, format!("model: {model}"))
    }

    /// The text Claude Code compacts the conversation on.
    pub fn prompt_too_long(tokens: Option<u64>, window: Option<u64>) -> Self {
        let message = match (tokens, window) {
            (Some(n), Some(max)) => format!("prompt is too long: {n} tokens > {max} maximum"),
            (None, Some(max)) => {
                format!(
                    "prompt is too long: it does not fit the model's {max} token context window"
                )
            }
            _ => "prompt is too long: it does not fit the model's context window".into(),
        };
        Self::new(400, message)
    }

    /// The prompt fits, but not with `max_tokens` on top. Claude Code lowers
    /// `max_tokens` on this text and sends the request again.
    pub fn max_tokens_too_large(prompt: u64, max_tokens: u64, window: u64) -> Self {
        Self::new(
            400,
            format!(
                "input length and `max_tokens` exceed context limit: {prompt} + {max_tokens} > \
                 {window}, decrease input length or `max_tokens` and try again"
            ),
        )
    }

    /// The `error.type` of this status.
    pub fn kind(&self) -> &'static str {
        match self.status {
            401 => "authentication_error",
            402 => "billing_error",
            403 => "permission_error",
            404 => "not_found_error",
            409 => "conflict_error",
            413 => "request_too_large",
            429 => "rate_limit_error",
            504 => "timeout_error",
            // 503 is what this server sends when it is busy or not ready:
            // Anthropic's word for that is `overloaded_error`.
            503 | 529 => "overloaded_error",
            400..=499 => "invalid_request_error",
            _ => "api_error",
        }
    }

    pub fn body(&self, request_id: &str) -> String {
        let mut error = json!({"type": self.kind(), "message": self.message});
        if let Some(code) = self.code {
            error["details"] = json!({ "error_code": code });
        }
        json!({"type": "error", "error": error, "request_id": request_id}).to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn body_has_the_documented_shape() {
        let v: serde_json::Value =
            serde_json::from_str(&ApiError::extra_input("context_management").body("req_1"))
                .unwrap();
        assert_eq!(
            v,
            json!({"type": "error", "request_id": "req_1", "error": {
                "type": "invalid_request_error",
                "message": "context_management: Extra inputs are not permitted"}})
        );
    }

    #[test]
    fn prompt_too_long_uses_the_text_clients_compact_on() {
        assert_eq!(
            ApiError::prompt_too_long(Some(9), Some(8)).message,
            "prompt is too long: 9 tokens > 8 maximum"
        );
        for e in [
            ApiError::prompt_too_long(None, Some(8)),
            ApiError::prompt_too_long(None, None),
        ] {
            assert!(e.message.starts_with("prompt is too long"), "{e:?}");
        }
    }
}
