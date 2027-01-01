# Literature

Question under review: in a world where offspring are born on the parent, does a shorter movement step raise spatial assortment of founding lineages?

Search date: 2027-01-01. Scholarly sources opened: publisher pages, arXiv, PMC, JASSS, journal PDFs, and Google-indexed copies. Semantic Scholar's API returned HTTP 403; Google Scholar itself was not used as a separate interface. Two later rounds (AgentFarm-specific search; viscosity-and-density follow-ups) found no closer AgentFarm study.

Other names for the same idea: population viscosity, limited dispersal, natal philopatry, isolation by distance, spatial genetic structure, lineage segregation, clonal sectoring, positive assortment, restricted random walk.

## Closest works

| Work | Claim | System | Method | Effect size | Limits | Bearing | Read |
|---|---|---|---|---|---|---|---|
| Hamilton 1964a, *J. Theor. Biol.* 7:1–16 | Inclusive fitness; viscosity mentioned as a setting where neighbour effects matter | Genetic model | Analytical | No numeric assortment | Not a movement-step experiment | Names the viscosity idea | Full text |
| Hamilton 1964b, *J. Theor. Biol.* 7:17–52 | Neighbour relatedness is highest in the most viscous populations; social insects often viscous | Social insects, verbal | Comparative | Qualitative | No AgentFarm-like foragers | Predicts higher local relatedness when dispersal is slow | Full text |
| Taylor 1992, *Evol. Ecol.* 6:352–356 | Viscosity raises relatedness among interactants and among competitors; in a patch model the two effects cancel for altruism | Patch-structured population | Inclusive fitness | Cancellation, not an assortment coefficient | Asks about altruism, not whether assortment itself rises | Separates assortment from social consequences | Abstract |
| Wilson, Pollock & Dugatkin 1992, *Evol. Ecol.* 6:331–341 | Pure viscosity raises relatedness among interactants, but altruist patches cannot export productivity | Grid simulation, local birth | Simulation | Relatedness high; altruism not favoured | Fixed density; cooperation outcome | Confirms the assortment half of viscosity; warns that local competition also rises | Abstract |
| Queller 1994, *Evol. Ecol.* 8:70–73 | Viscosity raises neighbour relatedness and neighbour competition; Hamilton's rule still holds if relatedness is local | Viscous populations | Comment / theory | Qualitative | Not a movement-step test | Same split: assortment vs competition | Full text |
| Gardner & Foster 2008, in *Ecology of Social Evolution* | Limited dispersal is a general route to indirect benefits, offset by kin competition | Review | Review | Qualitative | Review, not a new measurement | Standard framing | Full text |
| Lion & van Baalen 2008, *Ecol. Lett.* 11:277–295 | Spatial self-structuring can favour cooperation; viscosity is generally beneficial when clustering lets cooperators reap local benefits; habitat saturation matters | Spatial ecological models | Review | Qualitative | Cooperation, not lineage labels | Predicts clustering under low dispersal, with ecological caveats | Full text |
| Mitteldorf & Wilson 2000, *J. Theor. Biol.* 204:481–496 | If density can rise, viscous altruist patches can be favoured | Grid, local interaction | Simulation | Qualitative reversal of 1992 | About altruism under fluctuating density | Contradicts the claim that viscosity never helps; still assumes local birth | Full text |
| Nadell, Foster & Xavier 2010, *PLoS Comput. Biol.* 6:e1000716 | Lineage segregation in growing cell groups rises when the active layer is thin | Individual-based microbial groups | Simulation, 50 replicates | Segregation index 0–1; segregation falls as δ rises | Immobile cells; growth, not walking | Closest lineage-assortment measure; cause is growth physics, not step length | Full text |
| Nowak & May 1992, *Nature* 359:826–829 | Spatial structure lets cooperator clusters persist | Lattice PD, immobile sites | Deterministic simulation | Clusters persist for b<2 | No movement, no kinship | Spatial clusters can be strategy clusters, not lineages | Full text |
| Smaldino & Schank 2012, *Theor. Popul. Biol.* 82:48–58 | Restricted random walks let cooperators keep clusters; exploratory walks break them. Limited dispersal is required | Mobile PD agents | Agent-based | Cooperator success tracks walk restriction (reported R² ≈ 0.98 in one figure) | Strategy assortment, not founding lineages | Closest movement-scale result: shorter walks preserve local groups | Full text |
| Meloni et al. 2009, *Phys. Rev. E* 79:067101 | Cooperation survives only if temptation and speed are not too high; above v≈0.1 cooperation dies | PD on a plane | Simulation | Threshold near v≈0.1 | Strategy, not kinship | Higher speed destroys clusters | Full text (arXiv) |
| Yang, Wang & Wang 2010, arXiv:1005.5453 | High migration breaks cooperator clusters; low migration can help | Lattice, plane, networks | Simulation | Qualitative | Strategy clusters | Movement scale changes spatial groups | Full text |
| Vainstein, Silva & Arenzon 2007, *J. Theor. Biol.* 244:722–728 | Unbiased mobility can enhance cooperation relative to never-move | Lattice PD | Simulation | Qualitative | Contradicts a simple "less movement, more structure" slogan | Mobility is not always the enemy of clusters | Full text |
| Joshi, Couzin & Levin 2017, *PLoS Comput. Biol.* 13:e1005732 | Mobility can create cooperator assortment through cohesion, without kin structure | Individual-based movers | Simulation + analysis | Qualitative oscillations | Assortment by trait, not lineage | Contradicts equating low mobility with the only path to assortment | Full text |
| Németh & Takács 2007, *JASSS* 10(3):4 | Local reproduction and interaction let altruism spread in viscous populations | Grid ABM | Simulation | Qualitative | Teaching/altruism, not movement step | JASSS example of limited dispersal | Full text |
| Aktipis 2011, *Evol. Hum. Behav.* | Walk-away from poor groups favours cooperation | ABM public goods | Simulation | Qualitative | Conditional movement | Movement rules can create groups without kinship | Full text |

## Synthesis

The literature agrees that when offspring stay near parents, neighbours are more related than a well-mixed draw. Hamilton stated that; Wilson, Pollock and Dugatkin measured high relatedness under pure viscosity; Nadell, Foster and Xavier measured lineage segregation with a spatial index. The fight in that literature is about whether the extra relatedness helps altruism, because kin also compete. This study does not ask that social question. It asks whether a shorter AgentFarm move step raises lineage assortment.

Movement papers mostly score strategy clusters in the Prisoner's Dilemma. Smaldino and Schank, Meloni et al., and Yang et al. find that longer or faster random movement breaks those clusters. Vainstein et al. and Joshi et al. show the reverse can happen: some mobility helps clusters form. So a shorter step is not guaranteed to raise assortment.

We found no prior work that varies AgentFarm `max_movement`, keeps offspring birth on the parent, and measures founding-lineage spatial assortment. AgentFarm docs describe `max_movement` and lineage fields; they do not report this contrast.

## Verdict

**Partly answered.** Limited dispersal raising local relatedness is established. Whether cutting AgentFarm's move step from 8 to 2 raises founding-lineage assortment in the development ecology is not. The question stays, narrowed to that engine, those two step lengths, and a lineage-assortment outcome rather than cooperation or census.
