"""Small compatibility helpers; cleanup must never obscure a solve failure."""
import logging

logger = logging.getLogger(__name__)


def release_solver_model(network):
    """Release an existing model across public/legacy and private-backed APIs.

    Older PyPSA stores `model` directly, newer versions back the public property
    with `_model`. A failed model build may leave neither attribute present.
    Only detach a slot that actually exists; do not create a private attribute.
    Missing/failed native cleanup must not replace the original exception.
    """
    try:
        state = vars(network)
        model = state.get('_model', state.get('model'))
        if model is None:
            return
        try:
            solver = getattr(model, 'solver_model', None)
            clear = getattr(solver, 'clear', None)
            if callable(clear):
                clear()
        finally:
            for key in ('_model', 'model'):
                if key in state and state[key] is model:
                    state[key] = None
    except Exception as error:
        logger.warning('Solver cleanup skipped (%s: %s).', type(error).__name__, error)


def dense_attribute(network, component, attribute):
    """Use the public Network API, with the legacy descriptor fallback."""
    method = getattr(network, 'get_switchable_as_dense', None)
    if callable(method):
        return method(component, attribute)
    from pypsa.descriptors import get_switchable_as_dense
    return get_switchable_as_dense(network, component, attribute)


def assemble_monthly_results(network, parts):
    """Join solved months using public APIs shared by PyPSA 0.32 and 1.0."""
    import pandas as pd
    for component in network.components:
        name = component if isinstance(component, str) else component.name
        if name == 'Network':  # Legacy metadata entry has no component tables.
            continue
        dynamic = network.dynamic(name)
        keys = set().union(*(part.dynamic(name).keys() for part in parts))
        for key in keys:
            frames = [part.dynamic(name).get(key, pd.DataFrame()) for part in parts]
            if any(not frame.empty for frame in frames):
                dynamic[key] = pd.concat(frames).reindex(network.snapshots)
        static = network.static(name)
        solved = parts[0].static(name)
        for column in solved.columns:
            if column.endswith('_nom_opt'):
                static[column] = solved[column]
    for attribute, value in (('objective', sum(part.objective for part in parts)),
                             ('objective_constant', sum(getattr(part, 'objective_constant', 0.) for part in parts))):
        descriptor = getattr(type(network), attribute, None)
        if isinstance(descriptor, property) and descriptor.fset is None:
            setattr(network, '_' + attribute, float(value))
        else:
            setattr(network, attribute, float(value))


def set_objective(network, value):
    """Set the reported objective on PyPSA versions with or without a setter."""
    descriptor = getattr(type(network), 'objective', None)
    if isinstance(descriptor, property) and descriptor.fset is None:
        setattr(network, '_objective', float(value))
    else:
        setattr(network, 'objective', float(value))
