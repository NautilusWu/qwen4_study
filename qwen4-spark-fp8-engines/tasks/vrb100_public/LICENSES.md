# VRB-100 public items: sources and licences

These 40 items are the public part of VRB-100 v1.0.0, copied byte for byte (sha256 below, the same as the set's own
freeze list). The other 60 items (dev 20, holdout 40) are private and not in this repository; only their ids and
per-item results are published, in `data/`.

| File | sha256 |
|---|---|
| `questions.jsonl` | `f1a6b2cce8ce290eeda589d69063c27347555aa1ae479b683b89a2a8e4bbb6ce` |
| `keys.jsonl` | `9b2d9a50db26797234f08bc8a4810c92b144613b812947ded61112f53f0d3e5f` |

`system_prompt.txt` is the system message of the VRB protocol, sent before every item.

## Licences

The items are adapted from openly licensed sources. Each item's `source` field gives the title, URL, exact location,
licence, attribution and the changes made. **These licences apply to the item files, not the MIT licence of the code.**

- **CC BY-SA 4.0** (16 items): adaptations of the NWERC 2025 problem set and of Keller and Trotter, *Applied Combinatorics*. The adapted items are shared under the same licence.
- **CC BY 4.0** (20 items): new instances built from CSPLib problem specifications, and items adapted from *forall x: Calgary*.
- **Apache 2.0** (4 items): ARC-AGI-2 public evaluation tasks, grids kept as in the pinned upstream version. Licence text: `ARC-AGI-2-LICENSE.txt`.

They may be in models' training data, since the sources are public.

| Item | Category | Design difficulty | Licence | Source |
|---|---|---|---|---|
| VRB-P001 | algorithm | expert | CC-BY-SA-4.0 | [NWERC 2025 Problem C: Canal Crossing](https://2025.nwerc.eu/problem-set.pdf#page=7) |
| VRB-P002 | algorithm | very_hard | CC-BY-SA-4.0 | [NWERC 2025 Problem K: KIT Finding](https://2025.nwerc.eu/problem-set.pdf#page=23) |
| VRB-P003 | algorithm | expert | CC-BY-SA-4.0 | [NWERC 2025 Problem H: Hasty Haul](https://2025.nwerc.eu/problem-set.pdf#page=17) |
| VRB-P004 | algorithm | very_hard | CC-BY-SA-4.0 | [Applied Combinatorics, Section 14.2, Matchings in Bipartite Graphs](https://appliedcombinatorics.org/book/s_flowapplications_bip-match.html) |
| VRB-P005 | algorithm | very_hard | CC-BY-SA-4.0 | [NWERC 2025 Problem I: Illuminated Stalls](https://2025.nwerc.eu/problem-set.pdf#page=19) |
| VRB-P006 | algorithm | hard | CC-BY-SA-4.0 | [NWERC 2025 Problem A: Arcade Crane](https://2025.nwerc.eu/problem-set.pdf#page=3) |
| VRB-P007 | algorithm | hard | CC-BY-SA-4.0 | [NWERC 2025 Problem G: Group Photo](https://2025.nwerc.eu/problem-set.pdf#page=15) |
| VRB-P008 | algorithm | expert | CC-BY-SA-4.0 | [NWERC 2025 Problem J: Juggling Keys](https://2025.nwerc.eu/problem-set.pdf#page=21) |
| VRB-P009 | error_insufficiency | hard | CC-BY-4.0 | [forall x: Calgary · §44 Functional completeness](https://forallx.openlogicproject.org/forallxyyc.html) |
| VRB-P010 | error_insufficiency | very_hard | CC-BY-4.0 | [forall x: Calgary · §27 Definite descriptions](https://forallx.openlogicproject.org/forallxyyc.html) |
| VRB-P011 | error_insufficiency | very_hard | CC-BY-4.0 | [forall x: Calgary · §32 Using interpretations](https://forallx.openlogicproject.org/forallxyyc.html) |
| VRB-P012 | error_insufficiency | expert | CC-BY-4.0 | [forall x: Calgary · §24 Multiple generality](https://forallx.openlogicproject.org/forallxyyc.html) |
| VRB-P013 | error_insufficiency | hard | CC-BY-4.0 | [forall x: Calgary · §11 Complete truth tables](https://forallx.openlogicproject.org/forallxyyc.html) |
| VRB-P014 | error_insufficiency | very_hard | CC-BY-4.0 | [forall x: Calgary · §43 Normal forms](https://forallx.openlogicproject.org/forallxyyc.html) |
| VRB-P015 | error_insufficiency | expert | CC-BY-4.0 | [forall x: Calgary · §12 Semantic concepts](https://forallx.openlogicproject.org/forallxyyc.html) |
| VRB-P016 | error_insufficiency | expert | CC-BY-4.0 | [forall x: Calgary · §42 Semantics for ML](https://forallx.openlogicproject.org/forallxyyc.html) |
| VRB-P017 | logic | very_hard | CC-BY-4.0 | [CSPLib problem 001 · Car Sequencing](https://www.csplib.org/Problems/prob001/) |
| VRB-P018 | logic | hard | CC-BY-4.0 | [CSPLib problem 076 · Costas Arrays](https://www.csplib.org/Problems/prob076/) |
| VRB-P019 | logic | hard | CC-BY-4.0 | [CSPLib problem 012 · Nonogram](https://www.csplib.org/Problems/prob012/) |
| VRB-P020 | logic | expert | CC-BY-4.0 | [CSPLib problem 044 · Steiner triple systems](https://www.csplib.org/Problems/prob044/) |
| VRB-P021 | logic | expert | CC-BY-4.0 | [CSPLib problem 024 · Langford's number problem](https://www.csplib.org/Problems/prob024/) |
| VRB-P022 | logic | very_hard | CC-BY-4.0 | [CSPLib problem 080 · Blocked n-Queens Problem](https://www.csplib.org/Problems/prob080/) |
| VRB-P023 | logic | expert | CC-BY-4.0 | [CSPLib problem 010 · Social Golfers Problem](https://www.csplib.org/Problems/prob010/) |
| VRB-P024 | logic | very_hard | CC-BY-4.0 | [CSPLib problem 007 · All-Interval Series](https://www.csplib.org/Problems/prob007/) |
| VRB-P025 | math | expert | CC-BY-SA-4.0 | [Applied Combinatorics, Exercise 15.6.12](https://appliedcombinatorics.org/book/s_polya_exercises.html) |
| VRB-P026 | math | expert | CC-BY-SA-4.0 | [NWERC 2025 Problem E: Erratic Lights](https://2025.nwerc.eu/problem-set.pdf#page=11) |
| VRB-P027 | math | hard | CC-BY-SA-4.0 | [Applied Combinatorics, Exercise 8.8.25](https://appliedcombinatorics.org/book/s_genfunction_exercises.html) |
| VRB-P028 | math | very_hard | CC-BY-SA-4.0 | [Applied Combinatorics, Exercise 7.7.16](https://appliedcombinatorics.org/book/s_inclusion-exclusion_exercises.html) |
| VRB-P029 | math | hard | CC-BY-SA-4.0 | [NWERC 2025 Problem D: Dreamcatcher](https://2025.nwerc.eu/problem-set.pdf#page=9) |
| VRB-P030 | math | very_hard | CC-BY-SA-4.0 | [Applied Combinatorics, Exercise 9.9.13](https://appliedcombinatorics.org/book/s_recurrence_exercises.html) |
| VRB-P031 | math | very_hard | CC-BY-SA-4.0 | [NWERC 2025 Problem B: Bisecting Bargain](https://2025.nwerc.eu/problem-set.pdf#page=5) |
| VRB-P032 | math | expert | CC-BY-SA-4.0 | [Applied Combinatorics, Section 10.2, Conditional Probability and Independent Events](https://appliedcombinatorics.org/book/s_probability_conditional.html) |
| VRB-P033 | novel_rules | expert | Apache-2.0 | [ARC-AGI-2 public evaluation task e8686506](https://github.com/arcprize/ARC-AGI-2/blob/f3283f727488ad98fe575ea6a5ac981e4a188e49/data/evaluation/e8686506.json) |
| VRB-P034 | novel_rules | expert | Apache-2.0 | [ARC-AGI-2 public evaluation task 20270e3b](https://github.com/arcprize/ARC-AGI-2/blob/f3283f727488ad98fe575ea6a5ac981e4a188e49/data/evaluation/20270e3b.json) |
| VRB-P035 | novel_rules | very_hard | Apache-2.0 | [ARC-AGI-2 public evaluation task dbff022c](https://github.com/arcprize/ARC-AGI-2/blob/f3283f727488ad98fe575ea6a5ac981e4a188e49/data/evaluation/dbff022c.json) |
| VRB-P036 | novel_rules | very_hard | Apache-2.0 | [ARC-AGI-2 public evaluation task 7b5033c1](https://github.com/arcprize/ARC-AGI-2/blob/f3283f727488ad98fe575ea6a5ac981e4a188e49/data/evaluation/7b5033c1.json) |
| VRB-P037 | novel_rules | very_hard | CC-BY-4.0 | [CSPLib Problem 032: Maximum density still life](https://www.csplib.org/Problems/prob032/) |
| VRB-P038 | novel_rules | hard | CC-BY-4.0 | [CSPLib Problem 081: Black Hole](https://www.csplib.org/Problems/prob081/) |
| VRB-P039 | novel_rules | hard | CC-BY-4.0 | [CSPLib Problem 027: Alien Tiles Problem](https://www.csplib.org/Problems/prob027/) |
| VRB-P040 | novel_rules | expert | CC-BY-4.0 | [CSPLib Problem 037: Peg Solitaire](https://www.csplib.org/Problems/prob037/) |
