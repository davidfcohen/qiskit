use std::{ops::Add, result};

use ndarray::{ArcArrayD, Axis, ShapeError};
use num_complex::{Complex32, Complex64};
use thiserror::Error;

use seal::Sealed;

pub type Result<T> = result::Result<T, TensorError>;

#[derive(Debug, Error)]
pub enum TensorError {
    #[error("shape error")]
    Shape(#[from] ShapeError),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor<T> {
    data: ArcArrayD<T>,
}

impl<T: Sealed> Tensor<T> {
    pub fn new(values: impl IntoIterator<Item = T>, shape: &[usize]) -> Result<Self> {
        let values = values.into_iter().collect();
        let data = ArcArrayD::from_shape_vec(shape, values)?;
        Ok(Self { data })
    }
}

impl<T> Tensor<T> {
    pub fn shape(&self) -> &[usize] {
        self.data.shape()
    }
}

impl<T: Clone> Tensor<T> {
    pub fn get(&self, index: usize) -> Option<Entry<T>> {
        match self.data.ndim() {
            0 => None,
            1 => self.data.get(index).cloned().map(Entry::Scalar),
            2.. => {
                let len = *self.shape().first().expect("has 2+ dimensions");
                (index < len).then(|| {
                    let mut tensor = self.clone();
                    tensor.data.index_axis_inplace(Axis(0), index);
                    Entry::Tensor(tensor)
                })
            }
        }
    }

    pub fn cast<U>(&self) -> Tensor<U>
    where
        U: Sealed + Clone + From<T>,
    {
        let values = self.data.iter().cloned().map(U::from);
        Tensor::new(values, self.shape()).expect("values fit shape")
    }
}

impl<T> Add for &Tensor<T>
where
    T: Clone + Add<T>,
{
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        // There's some recusion error here.. Why?
        // let data = (&self.data + &rhs.data).into_shared();
        // Self { data }
        todo!()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Entry<T> {
    Scalar(T),
    Tensor(Tensor<T>),
}

impl Sealed for Complex64 {}

impl Sealed for Complex32 {}

impl Sealed for f32 {}

impl Sealed for f64 {}

impl Sealed for i8 {}

impl Sealed for i16 {}

impl Sealed for i32 {}

impl Sealed for i64 {}

impl Sealed for u8 {}

impl Sealed for u16 {}

impl Sealed for u32 {}

impl Sealed for u64 {}

mod seal {
    pub trait Sealed {}
}
