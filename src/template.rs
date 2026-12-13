//! Renders the chat template stored in the model file, which is written for Python's Jinja.

use anyhow::{Context as _, Result};
use minijinja::{Environment, Error, ErrorKind, Value};
use serde_json::{Map, Value as Json};

pub struct Template {
    env: Environment<'static>,
}

impl Template {
    pub fn new(source: &str) -> Result<Self> {
        // `{% generation %}` only marks training text, and only Python knows the tag.
        let tags = regex::Regex::new(r"\{%-?\s*(end)?generation\s*-?%\}")?;
        let source = tags.replace_all(source, "").into_owned();

        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function(
            "raise_exception",
            |message: String| -> Result<Value, Error> {
                Err(Error::new(ErrorKind::InvalidOperation, message))
            },
        );
        env.add_filter("tojson", |value: Value| -> Result<Value, Error> {
            to_python_json(&value)
                .map(Value::from_safe_string)
                .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))
        });
        env.add_template_owned("chat", source)
            .context("the model's chat template does not compile")?;
        Ok(Self { env })
    }

    pub fn render(&self, variables: &Map<String, Json>) -> Result<String> {
        Ok(self.env.get_template("chat")?.render(variables)?)
    }
}

/// JSON spaced like Python's `json.dumps`, which is what the model saw in training.
fn to_python_json<T: serde::Serialize>(value: &T) -> serde_json::Result<String> {
    struct Spaced;

    impl serde_json::ser::Formatter for Spaced {
        fn begin_array_value<W: ?Sized + std::io::Write>(
            &mut self,
            writer: &mut W,
            first: bool,
        ) -> std::io::Result<()> {
            if first {
                Ok(())
            } else {
                writer.write_all(b", ")
            }
        }

        fn begin_object_key<W: ?Sized + std::io::Write>(
            &mut self,
            writer: &mut W,
            first: bool,
        ) -> std::io::Result<()> {
            if first {
                Ok(())
            } else {
                writer.write_all(b", ")
            }
        }

        fn begin_object_value<W: ?Sized + std::io::Write>(
            &mut self,
            writer: &mut W,
        ) -> std::io::Result<()> {
            writer.write_all(b": ")
        }
    }

    let mut out = Vec::new();
    value.serialize(&mut serde_json::Serializer::with_formatter(
        &mut out, Spaced,
    ))?;
    Ok(String::from_utf8_lossy(&out).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_is_spaced_like_python_and_keeps_order() {
        let value = json!({"b": 1, "a": ["<x>", "y"]});
        assert_eq!(
            to_python_json(&value).unwrap(),
            r#"{"b": 1, "a": ["<x>", "y"]}"#
        );
    }
}
