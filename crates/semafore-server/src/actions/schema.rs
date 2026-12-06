//! Argument validation for proposed actions: the JSON Schema subset the SDKs generate.
//!
//! Supported: `type` (one name or a list), `properties`, `required`,
//! `additionalProperties: false`, `items`, `enum`, `minimum`/`maximum`, `minLength`/`maxLength`
//! and `maxItems`. Unknown keywords are ignored, never trusted: the executor still receives
//! only what passed these checks.

use serde_json::Value;

/// Checks `value` against `schema`. The error names the first offending path.
pub fn validate(schema: &Value, value: &Value) -> Result<(), String> {
    check(schema, value, "arguments")
}

fn check(schema: &Value, value: &Value, path: &str) -> Result<(), String> {
    let Some(schema) = schema.as_object() else {
        return Ok(());
    };
    if let Some(types) = schema.get("type") {
        let names: Vec<&str> = match types {
            Value::String(t) => vec![t.as_str()],
            Value::Array(ts) => ts.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        };
        if !names.is_empty() && !names.iter().any(|t| is_type(value, t)) {
            return Err(format!("{path} must be {}", names.join(" or ")));
        }
    }
    if let Some(options) = schema.get("enum").and_then(Value::as_array)
        && !options.contains(value)
    {
        return Err(format!("{path} is not one of the allowed values"));
    }
    if let Some(n) = value.as_f64() {
        if schema
            .get("minimum")
            .and_then(Value::as_f64)
            .is_some_and(|m| n < m)
        {
            return Err(format!("{path} is below its minimum"));
        }
        if schema
            .get("maximum")
            .and_then(Value::as_f64)
            .is_some_and(|m| n > m)
        {
            return Err(format!("{path} is above its maximum"));
        }
    }
    if let Some(s) = value.as_str() {
        let len = s.chars().count() as u64;
        if schema
            .get("minLength")
            .and_then(Value::as_u64)
            .is_some_and(|m| len < m)
        {
            return Err(format!("{path} is too short"));
        }
        if schema
            .get("maxLength")
            .and_then(Value::as_u64)
            .is_some_and(|m| len > m)
        {
            return Err(format!("{path} is too long"));
        }
    }
    if let Some(items) = value.as_array() {
        if schema
            .get("maxItems")
            .and_then(Value::as_u64)
            .is_some_and(|m| items.len() as u64 > m)
        {
            return Err(format!("{path} has too many items"));
        }
        if let Some(item_schema) = schema.get("items") {
            for (i, item) in items.iter().enumerate() {
                check(item_schema, item, &format!("{path}[{i}]"))?;
            }
        }
    }
    if let Some(obj) = value.as_object() {
        let props = schema.get("properties").and_then(Value::as_object);
        for name in schema
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            if !obj.contains_key(name) {
                return Err(format!("{path}.{name} is required"));
            }
        }
        let closed = schema.get("additionalProperties") == Some(&Value::Bool(false));
        for (name, v) in obj {
            match props.and_then(|p| p.get(name)) {
                Some(s) => check(s, v, &format!("{path}.{name}"))?,
                None if closed => return Err(format!("{path}.{name} is not allowed")),
                None => {}
            }
        }
    }
    Ok(())
}

fn is_type(value: &Value, name: &str) -> bool {
    match name {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "number" => value.is_number(),
        "integer" => value.is_i64() || value.is_u64(),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::validate;
    use serde_json::json;

    fn schema() -> serde_json::Value {
        json!({
            "type": "object",
            "properties": {
                "table": {"type": "integer", "minimum": 1, "maximum": 40},
                "time": {"type": "string", "maxLength": 5},
                "notes": {"type": ["string", "null"]},
                "tags": {"type": "array", "items": {"enum": ["window", "quiet"]}, "maxItems": 2},
            },
            "required": ["table", "time"],
            "additionalProperties": false,
        })
    }

    #[test]
    fn accepts_valid_arguments() {
        validate(&schema(), &json!({"table": 4, "time": "19:30"})).unwrap();
        validate(
            &schema(),
            &json!({"table": 4, "time": "19:30", "notes": null, "tags": ["quiet"]}),
        )
        .unwrap();
    }

    #[test]
    fn names_the_first_problem() {
        let cases = [
            (json!([]), "arguments must be object"),
            (json!({"time": "19:30"}), "arguments.table is required"),
            (
                json!({"table": 4.5, "time": "1"}),
                "arguments.table must be integer",
            ),
            (
                json!({"table": 0, "time": "1"}),
                "arguments.table is below its minimum",
            ),
            (
                json!({"table": 4, "time": "19:30:00"}),
                "arguments.time is too long",
            ),
            (
                json!({"table": 4, "time": "1", "x": 1}),
                "arguments.x is not allowed",
            ),
            (
                json!({"table": 4, "time": "1", "tags": ["loud"]}),
                "arguments.tags[0] is not one of the allowed values",
            ),
            (
                json!({"table": 4, "time": "1", "tags": ["quiet", "quiet", "quiet"]}),
                "arguments.tags has too many items",
            ),
        ];
        for (value, message) in cases {
            assert_eq!(validate(&schema(), &value).unwrap_err(), message);
        }
    }
}
