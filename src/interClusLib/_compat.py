"""
Old module paths kept working after the modules were renamed.

Every old path is registered in sys.modules as a stand-in module. Reading anything from it issues a
DeprecationWarning and returns the object from the new module, so

    from interClusLib.clustering.kmeans import IntervalKMeans

still works but warns. The stand-ins are registered when their package is imported, so the import
system never looks for the old files.
"""
import importlib
import sys
import types
import warnings


class _DeprecatedModule(types.ModuleType):
    """Stand-in for a renamed module: forwards attribute access to the new module, with a warning."""

    def __init__(self, old_name, new_name):
        super().__init__(old_name)
        self.__dict__['_new_name'] = new_name
        self.__dict__['__file__'] = None

    def __getattr__(self, name):
        new_name = self.__dict__['_new_name']
        if name == '__all__':
            # `from old_module import *`: warn once and export the public names of the new module
            warnings.warn(f"'{self.__name__}' is deprecated and will be removed in a future version; "
                          f"import from '{new_name}' instead", DeprecationWarning, stacklevel=2)
            new = importlib.import_module(new_name)
            return getattr(new, '__all__', [n for n in vars(new) if not n.startswith('_')])
        if not (name.startswith('__') and name.endswith('__')):
            warnings.warn(f"'{self.__name__}' is deprecated and will be removed in a future version; "
                          f"import '{name}' from '{new_name}' instead", DeprecationWarning, stacklevel=2)
        return getattr(importlib.import_module(new_name), name)

    def __dir__(self):
        return dir(importlib.import_module(self.__dict__['_new_name']))


def deprecated_modules(package, renames):
    """
    Register stand-ins for renamed submodules of `package`.

    renames : dict mapping an old submodule name (relative to `package`) to the full name of the new
    module. Returns a module-level __getattr__ for the package, so that `from package import OldName`
    also finds the stand-in when OldName is not otherwise an attribute of the package.
    """
    stand_ins = {}
    for old, new in renames.items():
        full = f"{package}.{old}"
        stand_ins[old] = sys.modules.setdefault(full, _DeprecatedModule(full, new))

    def __getattr__(name):
        if name in stand_ins:
            return stand_ins[name]
        raise AttributeError(f"module '{package}' has no attribute '{name}'")

    return __getattr__


def deprecated_alias(cls, old_name, removed_in="a future version"):
    """A subclass of `cls` named `old_name` that warns when instantiated (for renamed classes)."""

    def __init__(self, *args, **kwargs):
        warnings.warn(f"{old_name} is deprecated and will be removed in {removed_in}; use {cls.__name__}",
                      DeprecationWarning, stacklevel=2)
        cls.__init__(self, *args, **kwargs)

    return type(old_name, (cls,), {'__init__': __init__, '__doc__': f"Deprecated alias of {cls.__name__}.",
                                   '__module__': cls.__module__})
