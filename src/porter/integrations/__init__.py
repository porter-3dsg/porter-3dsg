"""Optional mapper integrations.

Integration modules are intentionally not imported here.  In particular,
``import porter`` and ``import porter.integrations`` must not import Torch,
Open3D, FAISS, or ConceptGraphs.  Opt in explicitly with
``porter.integrations.conceptgraphs``.
"""

__all__: list[str] = []
