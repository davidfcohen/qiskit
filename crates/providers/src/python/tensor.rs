use ndarray::{ArcArrayD, Axis};
use pyo3::{
    IntoPyObjectExt,
    exceptions::{PyIndexError, PyTypeError, PyValueError},
    prelude::*,
};

use crate::tensor::{DType, Dim, PrngKind, Tensor, TensorType, promotion};

#[pyclass(
    frozen,
    from_py_object,
    eq,
    eq_int,
    hash,
    name = "DType",
    rename_all = "SCREAMING_SNAKE_CASE"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyDType {
    Complex64,
    Complex128,
    Float32,
    Float64,
    Int8,
    Int16,
    Int32,
    Int64,
    IntU8,
    IntU16,
    IntU32,
    IntU64,
    Bit,
    KeyPhilo4x32,
    Pauli,
}

impl From<DType> for PyDType {
    fn from(value: DType) -> Self {
        match value {
            DType::C128 => Self::Complex128,
            DType::C64 => Self::Complex64,
            DType::F64 => Self::Float64,
            DType::F32 => Self::Float32,
            DType::I64 => Self::Int64,
            DType::I32 => Self::Int32,
            DType::I16 => Self::Int16,
            DType::I8 => Self::Int8,
            DType::U64 => Self::IntU64,
            DType::U32 => Self::IntU32,
            DType::U16 => Self::IntU16,
            DType::U8 => Self::IntU8,
            DType::Bit => Self::Bit,
            DType::Key(kind) => match kind {
                PrngKind::Philox4x32 => Self::KeyPhilo4x32,
            },
            DType::Pauli => Self::Pauli,
        }
    }
}

impl From<PyDType> for DType {
    fn from(value: PyDType) -> Self {
        match value {
            PyDType::Complex64 => Self::C64,
            PyDType::Complex128 => Self::C128,
            PyDType::Float32 => Self::F32,
            PyDType::Float64 => Self::F64,
            PyDType::Int8 => Self::I8,
            PyDType::Int16 => Self::I16,
            PyDType::Int32 => Self::I32,
            PyDType::Int64 => Self::I64,
            PyDType::IntU8 => Self::U8,
            PyDType::IntU16 => Self::U16,
            PyDType::IntU32 => Self::U32,
            PyDType::IntU64 => Self::U64,
            PyDType::Bit => Self::Bit,
            PyDType::KeyPhilo4x32 => Self::Key(PrngKind::Philox4x32),
            PyDType::Pauli => Self::Pauli,
        }
    }
}

#[pymethods]
impl PyDType {
    pub fn promote(&self, target: PyDType) -> PyResult<PyDType> {
        let a = (*self).into();
        let b = target.into();

        promotion(a, b).map(PyDType::from).ok_or_else(|| {
            let a = self.__pyo3__repr__();
            let b = self.__pyo3__repr__();
            let message = format!("promotion invalid for {a} and {b}");
            PyValueError::new_err(message)
        })
    }
}

#[pyclass(frozen, eq, hash, name = "TensorType")]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PyTensorType(TensorType);

#[pymethods]
impl PyTensorType {
    #[new]
    pub fn new(r#type: PyDType, shape: PyShape) -> Self {
        Self(TensorType {
            dtype: r#type.into(),
            shape: shape.to_dim_vec(),
        })
    }

    #[getter]
    pub fn r#type(&self) -> PyDType {
        self.0.dtype.into()
    }

    #[getter]
    pub fn shape(&self) -> Vec<PyDim> {
        self.0.shape.iter().map(PyDim::new).collect()
    }
}

#[derive(Debug, Clone, FromPyObject)]
pub enum PyShape {
    #[pyo3(annotation = "int | Bound")]
    Scalar(PyDim),
    #[pyo3(annotation = "Sequence[int | Bound]")]
    Sequence(Vec<PyDim>),
}

impl PyShape {
    fn to_dim_vec(&self) -> Vec<Dim> {
        match self {
            PyShape::Scalar(dim) => vec![dim.to_dim()],
            PyShape::Sequence(dims) => dims.iter().map(PyDim::to_dim).collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, FromPyObject, IntoPyObject)]
pub enum PyDim {
    #[pyo3(annotation = "int")]
    Fixed(usize),
    #[pyo3(annotation = "Bound")]
    Bound(PyBound),
}

impl PyDim {
    fn new(dim: &Dim) -> Self {
        match dim {
            Dim::Fixed(size) => Self::Fixed(*size),
            Dim::Bounded { max } => Self::Bound(PyBound { max: *max }),
        }
    }

    fn to_dim(&self) -> Dim {
        match self {
            Self::Fixed(size) => Dim::Fixed(*size),
            Self::Bound(bound) => Dim::Bounded { max: bound.max },
        }
    }
}

#[pyclass(frozen, from_py_object, eq, hash, name = "Bound")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyBound {
    #[pyo3(get)]
    max: usize,
}

#[pyclass(frozen, eq, name = "Tensor")]
#[derive(Debug, Clone, PartialEq)]
pub struct PyTensor(Tensor);

#[pymethods]
impl PyTensor {
    pub fn dtype(&self) -> PyDType {
        self.0.dtype().into()
    }

    pub fn shape(&self) -> &[usize] {
        self.0.shape()
    }

    pub fn pow(&self, other: &PyTensor) -> PyResult<Self> {
        let tensor = self.0.pow(&other.0)?;
        Ok(Self(tensor))
    }

    pub fn broadcast(&self, shape: Vec<usize>) -> PyResult<Self> {
        let tensor = self.0.broadcast_to(&shape)?;
        Ok(Self(tensor))
    }

    pub fn cast(&self, target: PyDType) -> PyResult<Self> {
        use PyDType::*;

        const INVALID: &[PyDType] = &[Pauli, KeyPhilo4x32];
        let a = self.dtype();
        let b = target;

        if INVALID.contains(&a) || INVALID.contains(&b) {
            let a = a.__pyo3__repr__();
            let b = b.__pyo3__repr__();
            let message = format!("cast invalid for {a} as {b}");
            Err(PyValueError::new_err(message))
        } else {
            let tensor = self.0.cast(target.into());
            Ok(Self(tensor))
        }
    }

    pub fn __len__(&self) -> PyResult<usize> {
        self.shape()
            .first()
            .copied()
            .ok_or_else(|| PyTypeError::new_err("tensor has 0 dimensions"))
    }

    pub fn __getitem__<'py>(&self, py: Python<'py>, i: isize) -> PyResult<Bound<'py, PyAny>> {
        match &self.0 {
            Tensor::C64(tensor) => get_numeric(py, tensor, i),
            Tensor::C128(tensor) => get_numeric(py, tensor, i),
            Tensor::F32(tensor) => get_numeric(py, tensor, i),
            Tensor::F64(tensor) => get_numeric(py, tensor, i),
            Tensor::I8(tensor) => get_numeric(py, tensor, i),
            Tensor::I16(tensor) => get_numeric(py, tensor, i),
            Tensor::I32(tensor) => get_numeric(py, tensor, i),
            Tensor::I64(tensor) => get_numeric(py, tensor, i),
            Tensor::U8(tensor) => get_numeric(py, tensor, i),
            Tensor::U16(tensor) => get_numeric(py, tensor, i),
            Tensor::U32(tensor) => get_numeric(py, tensor, i),
            Tensor::U64(tensor) => get_numeric(py, tensor, i),
            Tensor::Bit(tensor) => todo!(),
            Tensor::Key(tensor) => todo!(),
            Tensor::Pauli(tensor) => todo!(),
        }
    }

    pub fn __iter__(&self) -> PyResult<PyTensorIter> {
        Ok(PyTensorIter {
            tensor: self.0.clone(),
            next: 0,
        })
    }

    pub fn __add__(&self, other: &Self) -> Self {
        Self(&self.0 + &other.0)
    }

    pub fn __sub__(&self, other: &Self) -> Self {
        Self(&self.0 - &other.0)
    }

    pub fn __mul__(&self, other: &Self) -> Self {
        Self(&self.0 * &other.0)
    }

    pub fn __truediv__(&self, other: &Self) -> Self {
        Self(&self.0 / &other.0)
    }

    pub fn __mod__(&self, other: &Self) -> Self {
        Self(&self.0 % &other.0)
    }

    pub fn __rmod__(&self, other: &Self) -> Self {
        Self(&other.0 % &self.0)
    }

    pub fn __and__(&self, other: &Self) -> PyResult<Self> {
        let tensor = self.0.bitand_tensor(&other.0)?;
        Ok(Self(tensor))
    }

    pub fn __or__(&self, other: &Self) -> PyResult<Self> {
        let tensor = self.0.bitor_tensor(&other.0)?;
        Ok(Self(tensor))
    }

    pub fn __xor__(&self, other: &Self) -> PyResult<Self> {
        let tensor = self.0.bitxor_tensor(&other.0)?;
        Ok(Self(tensor))
    }
}

fn get_numeric<'py, T>(
    py: Python<'py>,
    tensor: &ArcArrayD<T>,
    i: isize,
) -> PyResult<Bound<'py, PyAny>>
where
    T: Clone + IntoPyObject<'py>,
    ArcArrayD<T>: Into<Tensor>,
{
    let len = get_outer_len(tensor).ok_or_else(|| {
        let message = "tensor has 0 dimensions";
        PyTypeError::new_err(message)
    })?;

    let i = map_python_index(len, i).ok_or_else(|| {
        let message = format!("index {i} out of bounds");
        PyIndexError::new_err(message)
    })?;

    let item = get_outer_item_py(py, tensor, i)?.expect("already checked bounds");
    Ok(item)
}

fn map_python_index(len: usize, i: isize) -> Option<usize> {
    usize::try_from(i)
        .map_or(len.checked_sub(i.unsigned_abs()), Some)
        .filter(|i| *i < len)
}

#[pyclass(name = "TensorIter")]
#[derive(Debug, Clone)]
pub struct PyTensorIter {
    tensor: Tensor,
    next: usize,
}

#[pymethods]
impl PyTensorIter {
    pub fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    pub fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let i = self.next;
        self.next += 1;

        match &self.tensor {
            Tensor::C64(tensor) => get_outer_item_py(py, tensor, i),
            Tensor::C128(tensor) => get_outer_item_py(py, tensor, i),
            Tensor::F32(tensor) => get_outer_item_py(py, tensor, i),
            Tensor::F64(tensor) => get_outer_item_py(py, tensor, i),
            Tensor::I8(tensor) => get_outer_item_py(py, tensor, i),
            Tensor::I16(tensor) => get_outer_item_py(py, tensor, i),
            Tensor::I32(tensor) => get_outer_item_py(py, tensor, i),
            Tensor::I64(tensor) => get_outer_item_py(py, tensor, i),
            Tensor::U8(tensor) => get_outer_item_py(py, tensor, i),
            Tensor::U16(tensor) => get_outer_item_py(py, tensor, i),
            Tensor::U32(tensor) => get_outer_item_py(py, tensor, i),
            Tensor::U64(tensor) => get_outer_item_py(py, tensor, i),
            Tensor::Bit(tensor) => todo!(),
            Tensor::Key(tensor) => todo!(),
            Tensor::Pauli(tensor) => todo!(),
        }
    }
}

fn get_outer_item_py<'py, T>(
    py: Python<'py>,
    tensor: &ArcArrayD<T>,
    i: usize,
) -> PyResult<Option<Bound<'py, PyAny>>>
where
    T: Clone + IntoPyObject<'py>,
    ArcArrayD<T>: Into<Tensor>,
{
    match get_outer_item(tensor, i) {
        Some(Item::Scalar(scalar)) => {
            let object = scalar.into_bound_py_any(py)?;
            Ok(Some(object))
        }
        Some(Item::Tensor(tensor)) => {
            let tensor = PyTensor(tensor.into());
            let object = tensor.into_bound_py_any(py)?;
            Ok(Some(object))
        }
        None => Ok(None),
    }
}

enum Item<T> {
    Scalar(T),
    Tensor(ArcArrayD<T>),
}

fn get_outer_item<T: Clone>(tensor: &ArcArrayD<T>, i: usize) -> Option<Item<T>> {
    let in_bounds = || i < get_outer_len(tensor).expect("has 2+ dimensions");

    match tensor.ndim() {
        1 => tensor.get(i).cloned().map(Item::Scalar),
        2.. if in_bounds() => {
            let mut inner = tensor.clone();
            inner.index_axis_inplace(Axis(0), i);
            Some(Item::Tensor(inner))
        }
        _ => None,
    }
}

fn get_outer_len<T>(tensor: &ArcArrayD<T>) -> Option<usize> {
    tensor.shape().first().copied()
}
