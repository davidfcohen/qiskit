use pyo3::{PyErr, exceptions::PyValueError};

use crate::{InvalidName, tensor::TensorError};

impl From<TensorError> for PyErr {
    fn from(error: TensorError) -> Self {
        let message = compose_error(&error);
        PyValueError::new_err(message)
    }
}

impl From<InvalidName> for PyErr {
    fn from(error: InvalidName) -> Self {
        let message = compose_error(&error);
        PyValueError::new_err(message)
    }
}

fn compose_error(error: &dyn std::error::Error) -> String {
    use std::fmt::Write;

    let mut message = error.to_string();

    let next = error;
    while let Some(error) = next.source() {
        write!(message, ": {error}").expect("should allocate");
    }

    message
}
