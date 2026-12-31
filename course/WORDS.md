# Words, numbers and units

Geologists and people who write models use different words, and each side takes its own for granted. This page explains
the words that the notebooks rely on, and names a notebook where each of them is at work. Look through it before a course, or keep
it open beside a notebook.

* [Heat and plates](#heat-and-plates)
* [How rock gives way](#how-rock-gives-way)
* [How a model is computed](#how-a-model-is-computed)
* [How a model is checked](#how-a-model-is-checked)
* [Numbers without a unit](#numbers-without-a-unit)
* [Units](#units)

## Heat and plates

* **Crust, Moho, mantle.** The crust is the light rock on top, about 35 km thick under most continents. The Moho is its base, and
  the mantle is everything from there down to the core. How hot it is at the Moho decides a good deal about rifts and
  mountains: [T12], [T18].
* **Lithosphere, asthenosphere.** The lithosphere is the cold and stiff shell that plates are made of, crust and uppermost mantle
  together, some 100 km thick. The asthenosphere is the hot, weak mantle under it: [T10], [T16].
* **Geotherm, adiabat.** A geotherm is the temperature at each depth. The adiabat is the geotherm of mantle that is well stirred. It
  rises slowly with depth, because rock warms a little when it is squeezed: [T10], [T16].
* **Conduction, advection, convection.** Conduction is heat that creeps through rock while the rock stands still: [T01]. Advection is
  anything that moving rock carries along, heat included: [T03]. Convection is flow that heat drives by itself: [T06].
* **Diffusivity.** How fast differences in temperature even out. In rock that takes some 30 000 years over a kilometre and a hundred times
  longer over ten: [T01], [T02].
* **Heat production.** The heat that uranium, thorium and potassium set free in the rock. Thick crust can melt on it: [T16].
* **Solidus, liquidus, latent heat.** Rock begins to melt at its solidus and is all liquid at its liquidus. What goes into the melting
  is the latent heat. It does not make the rock any hotter: [T16].
* **Slab, plume.** A slab is a plate on its way down into the mantle: [T15]. A plume is a column of hot rock on its way up: [T14], [T22].
* **Rift, inversion.** A rift is where a continent is pulled apart. It has a basin in the middle and raised flanks: [T11]. When it is pushed
  together again later, geologists speak of inversion: [T21].
* **Orogen, plateau, foreland basin.** An orogen is a mountain belt. Where it has grown wide, hot and flat it is a plateau: [T19]. The
  foreland basin is the trough that the belt bends into the plate in front of it: [T17], [T18].
* **Isostasy, root.** Lithosphere floats on the mantle as ice does on water. High mountains therefore stand on a root of thick crust. A
  column that floats by itself is said to be in Airy isostasy: [T11], [T17].
* **Flexure, elastic thickness.** A stiff plate does not let every column float by itself. It bends, and spreads a load over its
  surroundings. The elastic thickness says how stiff it is: [T17].

## How rock gives way

* **Stress, strain, strain rate.** Stress is force per area inside the rock. Strain says how far rock has been deformed, 0.1 for a tenth.
  The strain rate says how fast it happens.
* **Viscosity.** The stress that it takes to deform something at a given rate. Rock has a viscosity too, which is how a solid
  mantle can flow: [T04].
* **Creep.** The slow flow of hot, solid rock. Heat makes it faster, and so does stress, far more than in proportion: with twice the stress many
  rocks flow ten times as fast: [T10].
* **Yield stress, cohesion, friction angle.** Cold rock breaks at its yield stress. That grows with the weight above, and the friction angle
  says how steeply. Cohesion is the strength that is left when nothing presses: [T09].
* **Brittle, ductile, strength envelope.** Brittle rock breaks, ductile rock flows, and every depth does whatever takes less stress. The strength
  envelope is a drawing of that stress against depth: [T10].
* **Shear band.** A narrow zone that takes up most of the deformation. It is what a fault looks like in a model: [T09].
* **Strain weakening.** Rock that has been deformed becomes weaker. This is what keeps a fault where it is: [T10].
* **Critical taper.** The angle at the tip of a wedge of sand, or of a mountain front, that is just about to fail everywhere: [T20].

## How a model is computed

* **Grid, mesh, cell, timestep.** A model knows its fields at a finite number of points, on a grid or a mesh, whose smallest piece is a
  cell. It goes through time in steps.
* **Boundary conditions.** What is laid down at the edges. At a free-slip wall rock slides along but does not cross, at a no-slip wall it
  sticks: [T04]. A free surface moves with the rock and makes mountains and basins: [T11]. An open base lets mantle in and out: [T17].
* **Explicit, implicit.** An explicit scheme works out the new values from the old ones. It is simple, and it goes to pieces when the timestep is
  too long. An implicit scheme solves for all new values at once and can take longer steps: [T01].
* **Stokes flow.** Flow so slow that inertia plays no part. All forces balance at every moment, so it is enough to know where the
  rocks are and how stiff they are, and their velocity follows: [T04].
* **Finite differences, volumes, elements.** Three ways from equations to numbers. The first subtracts neighbours on a regular grid: [T01]. The second
  keeps a budget for every cell: [T06]. The third puts the answer together from simple pieces on a mesh of any shape: [T07].
* **Markers, level sets.** Two ways to remember which rock is where. Markers are points that travel with the flow: [T05]. A level set is a
  field that is one on one side of a boundary and zero on the other: [T10].
* **Picard, Newton.** Two ways to find a flow whose viscosity depends on the flow itself. Picard solves, corrects the viscosity and solves
  again. Newton also uses how the viscosity will change, which is faster near the answer and may fail far from it: [T09].
* **Direct, iterative.** A direct solver takes the matrix apart and gets the answer in one go. An iterative one improves a guess. Direct is
  the better choice for small models and iterative for large ones: [T08].
* **Process, MPI.** To use several processors a model is cut into pieces, one for each process. MPI is how the pieces talk to each
  other: [T08].

## How a model is checked

* **Stable.** Errors do not grow. A model can be stable and wrong: [T01].
* **Order, convergence.** An answer converges when it settles as the cells get smaller. With a scheme of second order, half the cell size leaves
  a quarter of the error: [T01], [T04].
* **Numerical diffusion.** Smearing that comes from the scheme and not from nature: [T03].
* **Residual, tolerance.** What is left over when a solution is put back into its equations, and how much of that is accepted: [T10].
* **Exact and manufactured solutions.** Some problems have an answer on paper: [T01]. For the others you can choose an answer, work out which
  forces would cause it, and see whether the solver gives it back: [T04].
* **Benchmark.** A problem that several codes have solved and whose results are published: [T06], [T22].
* **Richardson extrapolation.** The answers on two grids, neither of them good, and the order of the scheme give a third that is much better: [T06].
* **Budget.** What went in, less what went out, has to be what is still there. This holds for heat and for rock: [T06], [T16], [T20].

## Numbers without a unit

| | What it compares | |
|---|---|---|
| Courant number, Co | how far rock moves in one timestep, with the size of a cell. Many schemes fail above one | [T03] |
| Rayleigh number, Ra | the lift of hot rock, with the viscosity and the conduction that work against it. A layer heated from below starts to convect at some 660, or at 1700 between rigid plates. The mantle has millions | [T06], [T22] |
| Nusselt number, Nu | the heat that a convecting layer lets through, with what it would let through if it stood still | [T06], [T14] |

## Units

| | | |
|---|---|---|
| Myr, Ma | a million years: Myr for how long something took, Ma for how long ago it was | [T15] |
| cm/yr | the speed of plates, between one and ten or so. One cm/yr is 10 km in a million years | [T15] |
| Pa s | viscosity. Water has 10⁻³, honey about 10 and the mantle 10²¹ or more | [T04], [T15] |
| 1/s | strain rate. At 10⁻¹⁵ a plate gets three per cent longer in a million years | [T10] |
| MPa | stress and pressure. A kilometre of rock weighs some 27 MPa | [T09] |
| TN/m | the push or pull on a plate for every metre of its edge, in units of 10¹² N. What holds up Tibet is about 7 | [T13] |
| mW/m² | the heat that comes out of the ground. Old continents give off about 40, young and hot ones twice as much | [T10], [T16] |
| µW/m³ | heat production. Granite makes 2 to 3, and the mantle a hundred times less | [T16] |

[T01]: ../Notebooks/T01_heat_conduction_and_stability.ipynb
[T02]: ../Notebooks/T02_two_dimensional_diffusion.ipynb
[T03]: ../Notebooks/T03_advection_schemes.ipynb
[T04]: ../Notebooks/T04_stokes_flow_and_verification.ipynb
[T05]: ../Notebooks/T05_markers_and_the_falling_block.ipynb
[T06]: ../Notebooks/T06_thermal_convection_blankenbach.ipynb
[T07]: ../Notebooks/T07_gadopt_base_case.ipynb
[T08]: ../Notebooks/T08_parallel_scaling.ipynb
[T09]: ../Notebooks/T09_visco_plastic_localisation.ipynb
[T10]: ../Notebooks/T10_rifting.ipynb
[T11]: ../Notebooks/T11_free_surface.ipynb
[T12]: ../Notebooks/T12_mode_selection.ipynb
[T13]: ../Notebooks/T13_shortening.ipynb
[T14]: ../Notebooks/T14_annulus.ipynb
[T15]: ../Notebooks/T15_plate_driven_annulus.ipynb
[T16]: ../Notebooks/T16_thickened_crust_thermal_clock.ipynb
[T17]: ../Notebooks/T17_isostasy.ipynb
[T18]: ../Notebooks/T18_cold_and_hot_orogens.ipynb
[T19]: ../Notebooks/T19_melt_and_thick_crust.ipynb
[T20]: ../Notebooks/T20_critical_taper.ipynb
[T21]: ../Notebooks/T21_rift_inversion.ipynb
[T22]: ../Notebooks/T22_three_dimensions.ipynb
