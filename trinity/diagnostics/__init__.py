# -*- coding: utf-8 -*-
"""Diagnostic tooling for OMAD Phase-1 occupancy-drift experiments.

Online modules (:mod:`schema`, :mod:`canonicalize`, :mod:`logger`) are
stdlib-only so they can be imported inside Ray workflow actors without
pulling heavy dependencies. Offline modules (:mod:`build_dataset`,
:mod:`embed`, :mod:`probe`, :mod:`analysis`) lazily import torch /
transformers / pandas inside functions.
"""
