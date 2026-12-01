# Python API

The `lunopt` package, from its docstrings. The C++ API is documented in its headers (`include/lunopt/`), and every
option and result field of both languages is in the guide's [reference](guide/reference.md).

## Solving

```{eval-rst}
.. autoclass:: lunopt.Problem

.. autofunction:: lunopt.minimise

.. autoclass:: lunopt.Result

.. autoexception:: lunopt.PointRefused
```

## Diagnosis and sensitivity

```{eval-rst}
.. autofunction:: lunopt.diagnose

.. autofunction:: lunopt.sensitivity

.. autoclass:: lunopt.Sensitivity
   :members:
```

## pygmo

```{eval-rst}
.. autoclass:: lunopt.sqp
   :members: evolve, get_name, get_extra_info, get_log, get_last_result, set_verbosity
```
