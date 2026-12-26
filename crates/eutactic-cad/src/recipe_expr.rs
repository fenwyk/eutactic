//! Deterministic scalar expression parser & evaluator for declarative assembly recipes.
//!
//! Allows any numeric geometry or mate field in a `.eutactic.toml` or `.eutactic.json` recipe to
//! be written either as a bare number (`21.0`) or as a parametric formula referencing `[params]`
//! (e.g. `"housing_length * 0.5 + 4.0"`, `"clamp(bore_radius + 3.4, 14.0, 28.0)"`).

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

use glam::DVec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Error returned while parsing or evaluating a [`ScalarExpr`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ExprError {
    /// Syntax error at a character offset inside the expression string.
    #[error("Expression syntax error in '{expr}': {message}")]
    Syntax {
        /// Original expression text.
        expr: String,
        /// Plain-language diagnostic.
        message: String,
    },
    /// Referenced parameter name was not declared under `[params]`.
    #[error("Unknown parameter '{name}' in expression '{expr}'.")]
    UnknownParam {
        /// Unresolved identifier.
        name: String,
        /// Original expression text.
        expr: String,
    },
    /// Unknown function identifier.
    #[error(
        "Unknown function '{name}' in expression '{expr}'. Supported: min, max, clamp, abs, sqrt, pow, sin, cos, tan, atan2, sin_deg, cos_deg, floor, ceil, round."
    )]
    UnknownFunction {
        /// Unresolved function name.
        name: String,
        /// Original expression text.
        expr: String,
    },
    /// Invalid arithmetic operation (division by zero, `sqrt` of negative, non-finite result).
    #[error("Math evaluation error in '{expr}': {message}")]
    Math {
        /// Original expression text.
        expr: String,
        /// Plain-language explanation.
        message: String,
    },
}

/// Scalar value in a declarative recipe: either a literal float/integer or a parametric formula.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ScalarExpr {
    /// Direct numeric literal (`21.0` or `10`).
    Literal(f64),
    /// Parametric expression referencing `[params]` (e.g. `"housing_length * 0.5"`).
    Expr(String),
}

impl ScalarExpr {
    /// Constructs a literal [`ScalarExpr`].
    #[must_use]
    pub const fn literal(v: f64) -> Self {
        Self::Literal(v)
    }

    /// Constructs a formula [`ScalarExpr`].
    #[must_use]
    pub fn expr(s: impl Into<String>) -> Self {
        Self::Expr(s.into())
    }

    /// Evaluates this scalar against the resolved parameter table `params`.
    pub fn eval(&self, params: &BTreeMap<String, f64>) -> Result<f64, ExprError> {
        match self {
            Self::Literal(v) => {
                if v.is_finite() {
                    Ok(*v)
                } else {
                    Err(ExprError::Math {
                        expr: v.to_string(),
                        message: "literal value must be finite".to_string(),
                    })
                }
            }
            Self::Expr(src) => eval_expr_str(src, params),
        }
    }
}

impl From<f64> for ScalarExpr {
    fn from(value: f64) -> Self {
        Self::Literal(value)
    }
}

/// 3D vector whose components may be numeric literals or parametric formulas.
pub type Vec3Expr = [ScalarExpr; 3];

/// Evaluates a `[ScalarExpr; 3]` triple into a [`DVec3`].
pub fn eval_vec3(v: &Vec3Expr, params: &BTreeMap<String, f64>) -> Result<DVec3, ExprError> {
    Ok(DVec3::new(
        v[0].eval(params)?,
        v[1].eval(params)?,
        v[2].eval(params)?,
    ))
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    LParen,
    RParen,
    Comma,
}

fn tokenize(src: &str) -> Result<Vec<Token>, ExprError> {
    let mut tokens = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match b {
            b'+' => {
                tokens.push(Token::Plus);
                i += 1;
            }
            b'-' => {
                tokens.push(Token::Minus);
                i += 1;
            }
            b'*' => {
                tokens.push(Token::Star);
                i += 1;
            }
            b'/' => {
                tokens.push(Token::Slash);
                i += 1;
            }
            b'%' => {
                tokens.push(Token::Percent);
                i += 1;
            }
            b'(' => {
                tokens.push(Token::LParen);
                i += 1;
            }
            b')' => {
                tokens.push(Token::RParen);
                i += 1;
            }
            b',' => {
                tokens.push(Token::Comma);
                i += 1;
            }
            b'0'..=b'9' | b'.' => {
                let start = i;
                while i < bytes.len()
                    && (bytes[i].is_ascii_digit()
                        || bytes[i] == b'.'
                        || bytes[i] == b'e'
                        || bytes[i] == b'E'
                        || ((bytes[i] == b'+' || bytes[i] == b'-')
                            && i > start
                            && (bytes[i - 1] == b'e' || bytes[i - 1] == b'E')))
                {
                    i += 1;
                }
                let slice = &src[start..i];
                let val: f64 = slice.parse().map_err(|_| ExprError::Syntax {
                    expr: src.to_string(),
                    message: format!("invalid number '{slice}'"),
                })?;
                tokens.push(Token::Num(val));
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                tokens.push(Token::Ident(src[start..i].to_string()));
            }
            other => {
                return Err(ExprError::Syntax {
                    expr: src.to_string(),
                    message: format!("unexpected character '{}'", char::from(other)),
                });
            }
        }
    }

    Ok(tokens)
}

struct Parser<'a> {
    src: &'a str,
    tokens: Vec<Token>,
    pos: usize,
    params: &'a BTreeMap<String, f64>,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next_tok(&mut self) -> Option<Token> {
        let tok = self.tokens.get(self.pos).cloned();
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    fn parse_add_sub(&mut self) -> Result<f64, ExprError> {
        let mut lhs = self.parse_mul_div()?;
        loop {
            match self.peek() {
                Some(Token::Plus) => {
                    self.pos += 1;
                    lhs += self.parse_mul_div()?;
                }
                Some(Token::Minus) => {
                    self.pos += 1;
                    lhs -= self.parse_mul_div()?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul_div(&mut self) -> Result<f64, ExprError> {
        let mut lhs = self.parse_unary()?;
        loop {
            match self.peek() {
                Some(Token::Star) => {
                    self.pos += 1;
                    lhs *= self.parse_unary()?;
                }
                Some(Token::Slash) => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    if rhs.abs() < 1e-15 {
                        return Err(ExprError::Math {
                            expr: self.src.to_string(),
                            message: "division by zero".to_string(),
                        });
                    }
                    lhs /= rhs;
                }
                Some(Token::Percent) => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    if rhs.abs() < 1e-15 {
                        return Err(ExprError::Math {
                            expr: self.src.to_string(),
                            message: "modulo by zero".to_string(),
                        });
                    }
                    lhs %= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<f64, ExprError> {
        match self.peek() {
            Some(Token::Plus) => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(Token::Minus) => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<f64, ExprError> {
        match self.next_tok() {
            Some(Token::Num(v)) => Ok(v),
            Some(Token::LParen) => {
                let inner = self.parse_add_sub()?;
                match self.next_tok() {
                    Some(Token::RParen) => Ok(inner),
                    _ => Err(ExprError::Syntax {
                        expr: self.src.to_string(),
                        message: "missing closing ')'".to_string(),
                    }),
                }
            }
            Some(Token::Ident(name)) => {
                if self.peek() == Some(&Token::LParen) {
                    self.pos += 1;
                    let mut args = Vec::new();
                    if self.peek() != Some(&Token::RParen) {
                        loop {
                            args.push(self.parse_add_sub()?);
                            match self.peek() {
                                Some(Token::Comma) => {
                                    self.pos += 1;
                                }
                                Some(Token::RParen) => break,
                                _ => {
                                    return Err(ExprError::Syntax {
                                        expr: self.src.to_string(),
                                        message: format!("expected ',' or ')' in call to '{name}'"),
                                    });
                                }
                            }
                        }
                    }
                    self.pos += 1; // consume ')'
                    eval_builtin_fn(self.src, &name, &args)
                } else if name.eq_ignore_ascii_case("pi") {
                    Ok(PI)
                } else if name.eq_ignore_ascii_case("tau") {
                    Ok(TAU)
                } else if let Some(&v) = self.params.get(&name) {
                    Ok(v)
                } else {
                    Err(ExprError::UnknownParam {
                        name,
                        expr: self.src.to_string(),
                    })
                }
            }
            _ => Err(ExprError::Syntax {
                expr: self.src.to_string(),
                message: "unexpected end of expression".to_string(),
            }),
        }
    }
}

fn eval_builtin_fn(src: &str, name: &str, args: &[f64]) -> Result<f64, ExprError> {
    let arity_err = |expected: usize| ExprError::Syntax {
        expr: src.to_string(),
        message: format!(
            "function '{name}' expects {expected} argument(s), got {}",
            args.len()
        ),
    };
    match name {
        "abs" => {
            if args.len() != 1 {
                return Err(arity_err(1));
            }
            Ok(args[0].abs())
        }
        "sqrt" => {
            if args.len() != 1 {
                return Err(arity_err(1));
            }
            if args[0] < 0.0 {
                return Err(ExprError::Math {
                    expr: src.to_string(),
                    message: "sqrt of negative value".to_string(),
                });
            }
            Ok(args[0].sqrt())
        }
        "sin" => {
            if args.len() != 1 {
                return Err(arity_err(1));
            }
            Ok(args[0].sin())
        }
        "cos" => {
            if args.len() != 1 {
                return Err(arity_err(1));
            }
            Ok(args[0].cos())
        }
        "tan" => {
            if args.len() != 1 {
                return Err(arity_err(1));
            }
            Ok(args[0].tan())
        }
        "atan2" => {
            if args.len() != 2 {
                return Err(arity_err(2));
            }
            Ok(args[0].atan2(args[1]))
        }
        "pow" => {
            if args.len() != 2 {
                return Err(arity_err(2));
            }
            let out = args[0].powf(args[1]);
            if !out.is_finite() {
                return Err(ExprError::Math {
                    expr: src.to_string(),
                    message: "pow produced non-finite value".to_string(),
                });
            }
            Ok(out)
        }
        "round" => {
            if args.len() != 1 {
                return Err(arity_err(1));
            }
            Ok(args[0].round())
        }
        "sin_deg" => {
            if args.len() != 1 {
                return Err(arity_err(1));
            }
            Ok(args[0].to_radians().sin())
        }
        "cos_deg" => {
            if args.len() != 1 {
                return Err(arity_err(1));
            }
            Ok(args[0].to_radians().cos())
        }
        "floor" => {
            if args.len() != 1 {
                return Err(arity_err(1));
            }
            Ok(args[0].floor())
        }
        "ceil" => {
            if args.len() != 1 {
                return Err(arity_err(1));
            }
            Ok(args[0].ceil())
        }
        "min" => {
            if args.len() != 2 {
                return Err(arity_err(2));
            }
            Ok(args[0].min(args[1]))
        }
        "max" => {
            if args.len() != 2 {
                return Err(arity_err(2));
            }
            Ok(args[0].max(args[1]))
        }
        "clamp" => {
            if args.len() != 3 {
                return Err(arity_err(3));
            }
            Ok(args[0].clamp(args[1].min(args[2]), args[1].max(args[2])))
        }
        _ => Err(ExprError::UnknownFunction {
            name: name.to_string(),
            expr: src.to_string(),
        }),
    }
}

/// Evaluates an expression string `src` against parameter bindings `params`.
pub fn eval_expr_str(src: &str, params: &BTreeMap<String, f64>) -> Result<f64, ExprError> {
    let trimmed = src.trim();
    if trimmed.is_empty() {
        return Err(ExprError::Syntax {
            expr: src.to_string(),
            message: "empty expression".to_string(),
        });
    }
    let tokens = tokenize(trimmed)?;
    let mut parser = Parser {
        src: trimmed,
        tokens,
        pos: 0,
        params,
    };
    let val = parser.parse_add_sub()?;
    if parser.pos < parser.tokens.len() {
        return Err(ExprError::Syntax {
            expr: trimmed.to_string(),
            message: "unexpected trailing tokens".to_string(),
        });
    }
    if !val.is_finite() {
        return Err(ExprError::Math {
            expr: trimmed.to_string(),
            message: "expression evaluated to non-finite number".to_string(),
        });
    }
    Ok(val)
}

/// Evaluates derived `[locals]` formulas against `[params]` using dependency-order resolution
/// so locals may reference both `[params.*]` and other `[locals.*]` regardless of key order.
pub fn eval_locals(
    base_params: &BTreeMap<String, f64>,
    locals: &BTreeMap<String, ScalarExpr>,
) -> Result<BTreeMap<String, f64>, ExprError> {
    let mut env = base_params.clone();
    if locals.is_empty() {
        return Ok(env);
    }
    let mut pending: Vec<(&String, &ScalarExpr)> = locals.iter().collect();
    while !pending.is_empty() {
        let mut next_pending = Vec::new();
        let mut progressed = false;
        let mut last_err: Option<ExprError> = None;
        for (key, expr) in pending {
            match expr.eval(&env) {
                Ok(v) => {
                    env.insert(key.clone(), v);
                    progressed = true;
                }
                Err(e @ ExprError::UnknownParam { .. }) => {
                    last_err = Some(e);
                    next_pending.push((key, expr));
                }
                Err(other) => return Err(other),
            }
        }
        if !progressed {
            return Err(last_err.unwrap_or_else(|| ExprError::Syntax {
                expr: "locals".to_string(),
                message: "cyclic dependency in [locals]".to_string(),
            }));
        }
        pending = next_pending;
    }
    Ok(env)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluates_precedence_functions_and_params() {
        let mut p = BTreeMap::new();
        p.insert("outer_r".to_string(), 22.0);
        p.insert("length".to_string(), 34.0);

        let v1 = ScalarExpr::expr("length * 0.5 + 4.0").eval(&p).expect("v1");
        assert!((v1 - 21.0).abs() < 1e-12);

        let v2 = ScalarExpr::expr("-outer_r + clamp(length, 10.0, 28.0)")
            .eval(&p)
            .expect("v2");
        assert!((v2 - 6.0).abs() < 1e-12);

        let v3 = ScalarExpr::expr("cos_deg(60.0) * 2.0")
            .eval(&p)
            .expect("v3");
        assert!((v3 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn rejects_unknown_param_and_div_by_zero() {
        let p = BTreeMap::new();
        assert!(matches!(
            ScalarExpr::expr("missing_var + 1").eval(&p),
            Err(ExprError::UnknownParam { .. })
        ));
        assert!(matches!(
            ScalarExpr::expr("10.0 / (2.0 - 2.0)").eval(&p),
            Err(ExprError::Math { .. })
        ));
    }
}
