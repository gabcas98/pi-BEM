#!/usr/bin/env python3
"""Remove from parameter files the parameters that pi-BEM no longer has.

    python3 remove_old_parameters.py [--dry-run] FILE.prm ...

pi-BEM stops at a parameter it does not know. This script deletes the lines
of the parameters removed on 2026-12-29, with the comment right above them, and
the subsections left empty; the rest of a file does not change. It prints the values that were not those the
program now uses: only there can the results differ.
"""
import re
import sys

# The parameters, and the value that the program now uses; None where the
# value was read and ignored.
REMOVED = {
    'Adaptive quadrature absolute tolerance': '1e-12',
    'Adaptive quadrature maximum order': '128',
    'Adaptive quadrature order growth': '1.5',
    'Adaptive quadrature relative tolerance': '1e-8',
    'Additional refinement cycles': '0',
    'Additional refinement material ids': None,
    'Aspect ratio reduction after curvature refinement': 'false',
    'Boundary data on the exact surface': 'false',
    'Calderon dual bubble scaling': '1',
    'Calderon stabilization': '1',
    'Curvature refinement grading ratio': '0',
    'Detailed error diagnostics': None,
    'Enforce Laplace linear patch': 'false',
    'Exact geometry interpolation degree': '0',
    'Exact geometry interpolation tolerance': '1e-10',
    'Galerkin Duffy outer subdivisions': None,
    'Galerkin Neumann formulation': 'single_layer',
    'Galerkin adjoint block completion': None,
    'Galerkin adjoint component weighting': None,
    'Galerkin adjoint continuity': None,
    'Galerkin adjoint dual residual lift': None,
    'Galerkin adjoint dual residual stabilization': None,
    'Galerkin adjoint hybrid system': None,
    'Galerkin adjoint local eta scaling': None,
    'Galerkin adjoint primary eta scale': None,
    'Galerkin adjoint primary material id': None,
    'Galerkin adjoint primary material ids': None,
    'Galerkin adjoint secondary eta scale': None,
    'Galerkin analytical hypersingular RHS': None,
    'Galerkin component RHS diagnostics': None,
    'Galerkin fused right-hand side': None,
    'Galerkin hybrid complement mass regularization': None,
    'Galerkin hybrid conforming complement': None,
    'Galerkin hybrid exact trace diagnostics': None,
    'Galerkin hybrid first-kind polishing relaxation': None,
    'Galerkin hybrid first-kind polishing steps': None,
    'Galerkin hybrid local fluctuation regularization': None,
    'Galerkin hybrid local jump h scaling': None,
    'Galerkin hybrid local jump regularization': None,
    'Galerkin hybrid local mass material id': None,
    'Galerkin hybrid local mass radius max': None,
    'Galerkin hybrid local mass radius min': None,
    'Galerkin hybrid local mass regularization': None,
    'Galerkin light geometry': None,
    'Galerkin singular quadrature': 'sauter_schwab',
    'Granularity for TBB simple for cycles': None,
    'Hypersingular correction maximum relative update': None,
    'Hypersingular correction relaxation': None,
    'Hypersingular correction steps': '0',
    'MUMPS ordering': 'QAMD',
    'Maximum Number of Collocation Points per Childless Block': None,
    'Mixed Galerkin Dirichlet datum': 'projection',
    'Near singular subdivision': 'false',
    'Near singular subdivision maximum levels': None,
    'Near singular subdivision ratio': None,
    'Nodal normals': 'projection',
    'Number of Octree Levels': None,
    'Quasi singular quadrature order': None,
    'Remove hanging nodes': 'false',
}

LINE = re.compile(r'^\s*set\s+(.+?)\s*=\s*([^#]*?)\s*(?:#.*)?$')


def same(a, b):
    try:
        return float(a) == float(b)
    except ValueError:
        return a.lower() == b.lower()


def clean(text):
    """The text without the parameters, and the list of the (parameter,
    value) that differ from the values now in use."""
    kept, changed = [], []
    # Whether something went since the last line kept that is not blank.
    gap = False
    # Where the comment right above the last parameter removed begins.
    comment = None
    for line in text.splitlines(keepends=True):
        match = LINE.match(line)
        if match and match.group(1) in REMOVED:
            if comment is None:
                comment = len(kept)
                while comment > 0 and kept[comment - 1].lstrip()[:1] == '#':
                    comment -= 1
            gap = True
            value = REMOVED[match.group(1)]
            if value is not None and not same(match.group(2), value):
                changed.append(match.groups())
            continue
        # The comment goes too, unless other parameters follow it.
        if comment is not None and not match:
            del kept[comment:]
        comment = None
        # The end of a subsection that has nothing left.
        if gap and line.strip() == 'end':
            last = len(kept) - 1
            while last >= 0 and not kept[last].strip():
                last -= 1
            if last >= 0 and kept[last].split()[0] == 'subsection':
                del kept[last:]
                continue
        # One blank line between the neighbours of what went, not two.
        if not line.strip():
            if gap and kept and not kept[-1].strip():
                continue
        else:
            gap = False
        kept.append(line)
    return ''.join(kept), changed


def main():
    names = [name for name in sys.argv[1:] if name != '--dry-run']
    if not names:
        sys.exit(__doc__)
    count = 0
    for name in names:
        with open(name, newline='') as file:
            old = file.read()
        new, changed = clean(old)
        for parameter, value in changed:
            print(f'{name}: {parameter} was {value}, now '
                  f'{REMOVED[parameter]}')
        if new != old:
            count += 1
            if '--dry-run' not in sys.argv:
                with open(name, 'w', newline='') as file:
                    file.write(new)
    print(f'{count} of {len(names)} files changed')


if __name__ == '__main__':
    main()
