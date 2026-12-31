# What comes out of the exercises

Every notebook ends with exercises, under *Extend this*. This page says what came out when we did them, in the same
order. It is meant for those who teach with the suite, and for those who have tried and want to compare. The numbers
were found on two cores, in the conda environment and in the container. Yours should agree, apart from the last
digit and the times.

If something else comes out, that may be the more interesting result. [Tell
us](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials/issues).

* [The changes in the course notes](#the-changes-in-the-course-notes)
* [Three figures to play with](#three-figures-to-play-with)
* Part 1: [T00](#t00) · [T01](#t01) · [T02](#t02) · [T03](#t03) · [T04](#t04) · [T05](#t05) · [T06](#t06)
* Part 2: [T07](#t07) · [T08](#t08)
* Part 3: [T09](#t09) · [T10](#t10) · [T11](#t11) · [T12](#t12) · [T13](#t13)
* Part 4: [T14](#t14) · [T15](#t15)
* Part 5: [T16](#t16) · [T17](#t17) · [T18](#t18) · [T19](#t19) · [T20](#t20) · [T21](#t21)
* Part 6: [T22](#t22)

## The changes in the course notes

* **T01, `OVERSHOOT = 1.02`.** The scheme is as unstable as before. The sawtooth only grows by 4 % a step instead of
  20 %. It starts from the sixteenth digit and needs 870 steps to reach one kelvin, and 1030 to bury the anomaly.
* **T01, `SAFETY = 0.2`.** The errors get twice as large. The error of the timestep and that of the grid have
  opposite signs, and a shorter timestep leaves less of the one to make up for the other.
* **T06, `RA = 1e5`.** The layers are half as thick, 0.8, 1.5 and 3 cells across. The errors of the Nusselt number
  are four times as large as before, 10.7, 2.7 and 0.7 %. The last two grids together give 10.5340, and 10.5341 is
  published.
* **T20, `RAINY, RAIN = 15, 0.3`.** The belt is 8.6 thicknesses long instead of 14, close to the 1/√3 of the theory.
  Its slope stays about the same.
* **T16, `FACTOR = 1.5`.** The crust from which the mantle root has gone melts after 31 million years instead of 24,
  at its base, which is 52 km deep now. With the root it does not melt within 80.
* **T22, `STIFF, BELOW = 1.0, 0.23`.** The sheets and the wide cells are gone. Some thirty drops fall from the top,
  and the pattern is narrower than that of the model beside it, because the rock is softer.
* **T03, `NX = 400`.** The numerical diffusivity halves. **`CFL_LARGE = 2.0`:** every point of departure is a grid
  point, nothing has to be interpolated, and the shape comes back to thirteen digits.
* **T04, `CONTRAST = 1e6`.** The solver still converges at second order. It has to work with a viscosity that
  differs by a factor of 10¹² between two corners.

## Three figures to play with

These are the questions in [`explore.ipynb`](explore.ipynb). The sliders that are not mentioned stand where they are at the
start.

**How strong is a plate?**

1. *Hot enough for Tibet.* At 825 °C it takes 7 TN/m. The mantle takes up half of the force at 550 °C, 11 % at 700 °C
   and 3 % here. What is strong in a hot plate is its crust.
2. *Pulled.* It takes 22 TN/m to pull the plate and 47 to push it, a factor of two. Only rock that breaks feels the
   difference. Rock that flows takes the same stress either way.
3. *Thicker crust.* Stronger. With 50 km of crust it takes 103 TN/m instead of 47. The same temperature now lies 15 km
   deeper, so the rock above it is colder, and more of it breaks. At 750 °C the force goes from 10 to 13 TN/m and no
   further, because the crust that is added flows.
4. *Weak faults.* The hot one. At 750 °C the force falls from 10 TN/m to 3, at 450 °C from 98 to 21. With weak faults
   what holds up Tibet can shorten every plate whose Moho is hotter than some 650 °C.

**How does a plate bend?**

1. *A wider range.* Only slowly. Afloat, the middle would stand half a kilometre high. It stands at 1.3 km in a range of
   200 km, at 0.7 km in one of 400, and at 0.6 km in one of 600.
2. *The plain.* On a plate of 5, 10, 25, 50 and 100 km it is highest 117, 135, 207, 324 and 531 km from the middle. So
   the distance tells how stiff a plate is, and T18 reads it off its models with a ruler.
3. *Pushed.* It sinks. At 75 % of the force that folds the plate the middle of the range is a little lower than the plain
   far away. At 90 % it lies 1.8 km below it, between two swells that are 2.2 km high. The coldest plate of T18 looks
   like that.

**How steep is a mountain front?**

1. *Two faults.* With 30° for the rock, the fault under Nankai has between 9 and 10° and that under Hikurangi 12°. That is
   29 and 37 % of the friction of the rock.
2. *Other rock.* The ratio, or nearly. With rock of 20° it is 28 and 36 %, and with rock of 40° it is 33 and 42 %.
3. *No slope.* At 5°. The dip alone then makes the wedge thick enough at the back.

## T00

1. *The anomaly.* The mean temperature at each depth makes up 98 % of the variation, so a plot of the temperature
   shows mainly that it is hotter below. The anomaly, 120 K either way, shows what drives the flow. Its zero belongs
   in the middle of the colour map, and that is what `vik` is for.
2. *The strain rate beside the temperature.* It is largest where the arrows are short, near the corners of the
   cells, and thirty times smaller where the flow is fastest. What counts is how the velocity changes, not how large
   it is.
3. *The time for a figure.* 0.16 s up to 200 by 100 points, 0.24 s for 500 by 250 and 0.9 s for 2000 by 1000. The
   solver of T04 needs that long for 128 by 128 cells. Drawing never catches up with solving.

## T01

1. *Half the timestep.* The rate stays at 2, and the errors double (see above). With `SAFETY = 1/3` the two leading
   errors cancel. The rate becomes 4, and 201 points are enough for an error of 0.00007 K.
2. *Two per cent past the limit.* 870 steps to one kelvin and 1030 to 500 K. The sawtooth grows by a factor of 1.040
   a step, which is |1 − 4r|.
3. *Walls that are felt.* At `T_END = 600` the rates have fallen to 0.4, 0.2 and 0.1. At 1500 the difference is 3.8
   K or 4 % of the peak on every grid, at 6000 it is 45 %. The solver converges, to the solution for a rod with
   ends.
4. *Crank–Nicolson.* With 3, 6, 12, 24 and 48 steps the errors are 2.1, 0.46, 0.11, 0.029 and 0.007 K, four times
   smaller each time. Those of the implicit scheme go from 17 to 1.1 K and only halve.
5. *A step in temperature.* Second order if the point on the contact starts at the mean of the two sides: 0.20,
   0.049 and 0.012 K. If it starts cold, the contact is half a cell out of place, and the errors only halve: 20, 9.8
   and 4.9 K.

## T02

1. *Fixed sides.* Nothing for the first 0.8 million years. After 20 million it makes more than 1 K of difference
   within 17 km of a side.
2. *A second sill.* Half-way between them, at 35 km, the rock gets to 1011 K. One sill alone would have brought it
   to 889 K, the other to 853 K, and the geotherm is at 728 K. The two excesses add up, because the equation is
   linear.
3. *A deeper head.* It cools like the cylinder for a million years, to within 0.5 %. Then it cools faster, and its
   excess is 11 % smaller after 3 million years and 31 % after 6. The base of the box, 15 km below, is held at its
   temperature and takes the heat away.
4. *Half the spacing.* The explicit scheme takes 16 times as long, from 0.03 to 0.46 s: four times the points and
   four times the steps. The implicit one keeps its 25 steps and takes 5 times as long.

## T03

1. *Twice the points.* Yes, from 1.25 to 0.625 × 10⁻³. The Gaussian keeps 82 % of its height instead of 71 %.
2. *A flux limiter.* The error of the Gaussian falls at second order on average, and at order 1.4 at its peak, which
   the limiter cuts. The square stays between 0 and 1. On 200 points the mean error is 26 times smaller than that of
   upwind.
3. *Ten rounds.* No. The error is 0.08 after one round and 0.22 after ten, like the square root of the time, as a
   width that comes from diffusion does. After a hundred rounds the wave is flat and the error stops at 0.32.
4. *A Courant number of 2.* Each step goes back by exactly two points.

## T04

1. *The time of a solve.* 0.02 s on 32 cells a side, 0.12 on 64, 0.8 on 128, 9 on 256 and 27 on 384, which is about
   the third power. For thousands of steps 256 cells are too many. Then it is time for a solver that iterates (T08),
   or for keeping the factors as long as the viscosity stays the same.
2. *No slip.* The errors stay at 0.73. The flow that was made up slides along the walls, so it does not solve this
   problem. The solver converges at second order, to the flow that does.
3. *Corners averaged from the cells.* Still second order, for contrasts of 10³ and of 10⁶. The error of the velocity
   is 1.4 times as large, that of the pressure twice. If the viscosity jumps, all of it drops to first order (see
   5).
4. *A stiff block with `scaling="type"`.* The block should sink at 1.5 cm/yr. It stands still, while up to 250 cm/yr
   leak through the walls.
5. *A jump of 10⁶.* The pressure jumps as well. The fastest flow is 3.15, 3.36 and 3.45 × 10⁻³ on 32, 64 and 128
   cells. The steps halve: first order, as wherever a viscosity jumps from one cell to the next.

## T05

1. *The corners.* Not always. On 48 cells, with harmonic corners, the speed is 15 % too high with a harmonic mean in
   the cells and 12 % too low with a geometric one. With the arithmetic corners of the notebook the harmonic mean is
   the closest, 8 % too high. On 96 cells its errors have halved. A mean is a guess at what happens inside a cell,
   and smaller cells need less guessing.
2. *An arithmetic mean while the block sinks.* A cell that holds a little of the block is then almost as stiff as
   the block. The outermost cell of the block goes along with it, and its markers stay together to 0.1 km instead of
   straying 11 km. The stiff part has grown by that cell, and it is slower: 43 km in 3.4 million years instead of 59
   km in 3.0.
3. *A softer block.* At a contrast of 1000 the speed inside varies by 0.3 %, at 100 by 3 %, at 10 by 8 %. The three
   means are apart by factors of 1.64, 1.41 and 1.11. A block that is ten times as stiff as its surroundings has
   stretched by 2.6 km after 57 km.
4. *Fewer markers.* Four in a cell give the same answer to 0.1 %, and no cell is empty. With one in a cell, two to
   four of the 2304 are empty after twenty to thirty steps, and the speeds change by up to a quarter.
5. *Forward Euler.* After 50 steps the markers are up to 12 km apart, half of them by more than 1.5 km. It shows
   first above the block, where the flow closes behind it and the paths are most curved.
6. *A block that rises.* With 3100 kg/m³ and the viscosity of its surroundings it climbs at 3 to 4 cm/yr. A denser
   lid begins to drip beside it after 5 million years and gets close to the floor after 14. The block ends spread
   out below the surface.

## T06

1. *Ra = 10⁵.* The errors are four times as large on each grid, since the layers are half as thick and the scheme is
   of second order. The extrapolation lands all the same, to one part in 100 000.
2. *Past the limits.* On 32 cells 1.05 times the limit blows up after 463 steps, and 1.2 times after 125. On 16
   cells even 1.5 times the limit survives. The conductive limit is sharp. The advective one is a precaution.
3. *Rock that softens tenfold.* The two Nusselt numbers agree, 6.769 and 6.769. They have to, because in a steady
   state what comes in must go out. The cold layer is stiffer and thicker, and takes 58 % of the temperature
   difference. The inside is warmer for it, 0.56.
4. *A wide box.* Two cells, each as wide as deep, for the seeds 0, 1 and 2. A width of √2 does not fit. Of those
   that do, 2, 1, 2/3 and so on, 1 is the closest.

## T07

1. *A finer mesh.* The run takes eight times as long: twice as many steps, and four times as long for each, 0.38 s
   instead of 0.09. The time of a step grows with the number of cells, where the direct solve of T04 would have
   taken eight times as long. The Nusselt number comes down to 4.893, so its error falls from 0.70 to 0.18 %, by
   four. The velocity was right to a part in a million already.
2. *Coarse sampling.* Straight lines between 21 by 21 points miss the solution by up to 0.02, in the thin layers
   near the corners where the flow turns. With 81 by 81 it is 0.001. A heat flow read off the first two rows of the
   coarse points would be 6 % too low.
3. *T06 on 128 cells.* The difference falls to 0.00019, by 3.3 instead of 4. Against the finite elements on 80 by 80
   cells it is 0.00016, which is a full four times less than on 64. So a part of what is left belongs to the 40 by
   40 solution.

## T08

1. *More cores.* Our machine has two, so this is an estimate. The serial share comes out between 28 and 44 % from one
   run of the notebook to the next. With a third, Amdahl's law gives twice the speed on four cores and 2.4 times on
   eight, and beyond four the efficiency is below one half. Models side by side share nothing but the memory. How
   many of them run at full speed is for your machine to say.
2. *Weak scaling.* With twice the model on two processes the iterative solver takes 4 % longer, which is what it is
   built for. The direct one takes 1.5 times as long and the one that keeps its factors 1.4 times, because the work
   of factorising grows faster than the number of unknowns. On this small model they still win.
3. *A cube.* 20 cells a side, 216 000 unknowns, at 0.53 s a step. The table ends at 12 cells and 0.09 s, and time
   grows with the unknowns to the power 1.5, so 0.6 s a step means some 180 000 of them.

## T09

1. *Half the friction.* They do. The bands dip at 46.8° in shortening and at 49.3° in extension, 2.5° apart instead
   of 3.6°. Coulomb's angles are 37.5° and 52.5° now, Arthur's 41.3° and 48.8°. The bands stay near 45° in both
   cases, as Roscoe's angle has it.
2. *A stiffer layer.* In shortening yes: 9.6, 9.4 and 9.6 km on 64, 128 and 256 cells. In extension no: 4.7, 1.8 and
   1.1 km, always about two cells. There the mesh sets the width, not the model.
3. *Picard steps for the stiffer layer.* Newton's method needs 74 iterations by itself, 31 s, and six after five
   Picard steps, 5 s in all. They save 25 s, against 14 s for the softer layer. More of them do not help: with 50 it
   takes 24 s.
4. *A lower floor.* No rock in the model gets as soft as the floor. The softest is the layer at the base, at 10²¹ Pa
   s. The floor is there for the first iterations and for harder cases, and here it could be left out.

## T10

1. *Thinner and thicker crust.* With 30 km the Moho is at 457 °C, no crust creeps, and 18 km of mantle break. After
   1.6 million years half of the stretching takes up 22 km, and it stays that narrow. With 50 km the Moho is at 779
   °C, the lowest 22 km of the crust creep and the mantle does not break: 60 km, three times as wide.
2. *The size of the patch.* At 3 km the patch is two cells wide and the rock takes no notice: 82 km, no rift. The
   narrowest rift comes from 10 km. From 25 km on, the patch stretches as a whole, and the width grows with it: 26
   km, and 38 km for a patch of twice that size.
3. *Noise.* Not within 4 million years. Half of the stretching takes up 63 to 67 km in several places, and another
   random field puts the fastest of them elsewhere. T12 gives such models more time.
4. *Half of the weakening.* Not here. The rift starts, is 37 km wide after 1.6 million years and spreads again. With
   `weakest=0.25` it was 21 km.
5. *A cold plate under a push.* Without smoothing the changes get stuck near 6 × 10⁻⁴ and the step never converges.
   The pressure zigzags by some hundred megapascals between 25 and 50 km depth, every few cells. With 3 km the line
   is smooth and the step converges in 73 iterations.

## T11

1. *Crust of 30 km.* The flanks are lower, 1.2 km instead of 1.6, and the basin is shallower, 4.2 instead of 4.8 km.
   You may have expected the opposite, since the plate is stronger. But this rift has taken 9 km of crust off its
   axis instead of 12, and it is the load taken out of the middle that lifts the flanks.
2. *No weakening.* The surface sinks evenly and stands within 20 m of Airy's height. If all columns are alike, none
   has to carry another.
3. *Heat that moves.* Hardly in the width, which is 20 km instead of 21. It shows in the surface: the basin is 7.3
   km deep instead of 4.8, and the flanks are 2.1 km high. The mantle stays hot on its way up, and the plate above
   it goes on thinning.
4. *McKenzie's basin.* The crust under the axis has gone from 35 to 23 km, a factor of 1.5. For that he predicts 1.1
   km of subsidence, and the column by itself would sink by 1.6 km, because the model holds the temperatures and has
   no hot mantle to lift it. It stands 4.8 km down. He lets each column float. Here the plate holds the middle down.

## T12

1. *A patch in the hot column.* Yes, for these 12 million years. Half of the stretching takes up 43 km instead of
   132. A place that is weak from the start is an offer that even this plate takes.
2. *Four times as fast.* For the thin, cold column the cost of a rift goes from 0.67 to 1.19. With `DAMPER = 0` it
   is 0.48 at either speed, so all of the rise belongs to the damper. A quarter of it brings the cost back to 0.67,
   and the model agrees: after the same 60 km of stretching its rift is 18 km wide, and 55 km with the old damper.
3. *Two hundred steps.* After 40 million years the crust is 26 km thick instead of 45, and the Moho is at 625 °C
   instead of 700. In the map that is a long way down and to the left. It has not chosen yet: 107 km.
4. *A column on the rule.* The cost is 0.66, so the map says a narrow rift, 20 to 30 km. The model makes 22 km.

## T13

1. *Temperatures held.* The plate gets easier to push, by 16 % in 8 million years, instead of 18 % harder. The
   pulled one keeps its strength instead of losing 15 %. Thicker crust by itself is weaker, because crust that
   creeps takes the place of mantle that breaks. The extra strength comes from the cold that is carried down with
   the rock.
2. *Eighty steps.* The force is largest after 9 million years, 55.5 TN/m, and falls to 49.5 after 16. The crust in
   the middle is 82 km thick by then and its base is at 660 °C. Below it the mantle carries 8 TN/m, a quarter of
   what it did after 8 million years. Crust has taken the place of strong mantle.
3. *Half the friction.* At a depth of 10 km pushed rock is then 1.7 times as strong as pulled rock, not three times.
   For the whole plate it is 1.5 instead of 2.2. The curve meets the line at 716 °C instead of 762 °C.
4. *A hot plate.* The rift is still one rift, 32 km wide after 4 million years, at a force of 5 to 6 TN/m. The belt
   is none: half of the shortening takes up 90 km. It costs 8 to 10 TN/m, which is little enough for plates to
   supply.

## T14

1. *Two bulges and eight.* Four plumes and eight. Two are too few for this mantle, and each splits. More plumes do
   not always carry more: the Nusselt number is 8.3 with three, 10.0 with five and with six, 9.8 with seven and 9.5
   with eight.
2. *Ra = 10⁶.* Velocity and heat flow grow, and the number of plumes may change on the way: the models from three
   and from six bulges both end with four. The Nusselt numbers lie between 17 and 21, twice as high as before, where
   the power 1/3 would give 2.15 times. The ratio of the heat flows cannot change, since heat is conserved, and the
   inside stays between 0.37 and 0.39, because the argument for it does not contain the Rayleigh number.
3. *A sphere.* 1/(1 + f^(−3/2)) = 0.29, and the measured law gives 0.23. The argument has the right trend, and a
   mantle that is too hot. It takes both boundary layers to give way by the same rule, and in three dimensions they
   do not quite.
4. *Three plumes for longer.* The swings get smaller on both, from 30 % and more to 10 % on the coarse mesh and 5 %
   on the fine one. How fast depends on the mesh: on 96 by 24 cells they are still at 34 %, on 192 by 48 at 9 %. All
   meshes agree on three plumes, and on the heat flow to 2 %. When the swinging ends, none of them can tell. Near
   the point at which a steady state gives way to one that swings, small errors decide.

## T15

1. *The equator.* It holds 46 % of the motion. Today it crosses the trenches of Sumatra near 98°, of the seas around
   Sulawesi and Halmahera between 120 and 135°, one north of New Guinea near 150°, and that of Ecuador near 280°.
   There is cold rock under Indonesia and under South America down to the base, the farther east the deeper it lies.
   Under 150° it goes down to 400 km only: that trench is young.
2. *Half the expansion.* 5 × 10²² Pa s. Expansion and viscosity enter the model only through the Rayleigh number,
   and there as a ratio. The limit of section 6 moves with it.
3. *The spin left in.* The whole pattern turns by 6 to 7° towards smaller angles, at every depth alike. That is
   where the plates move on average, by 10° in all. The base slips freely, so nothing holds the mantle back, and
   rock that went down later has turned less.
4. *From 400 million years ago.* At 10²³ Pa s it is much the same mantle. The temperatures along the slice agree
   with those of the shorter run with a correlation of 0.7 to 0.9 down to 2000 km, and of 0.3 at the base. Its rock
   goes where the plates push it, and 250 million years are enough to forget the start. At 10²² Pa s the two mantles
   have nothing in common (below 0.1 at every depth). There the mantle makes currents of its own, and where they
   form is chance.

## T16

1. *A thrust.* The kink is gone after three million years. It starts with 630 K, has 150 K after one million years
   and 40 K after two. What lasts is the upper crust below the thrust. It goes on making heat at a depth of 35 to 52
   km, so the middle of the crust gets hotter than by even thickening: 825 °C at 50 km after 40 million years
   instead of 740 °C. It melts after 29 million years, not after 51.
2. *Only the upper crust melts.* The edge gets 320 km in 10 million years, 60 million years after thickening,
   instead of 580. The upper crust is hot enough to melt only near its base. Even the flow law alone gives a little
   more than before, 270 km instead of 240, because a lower crust that does not melt spends no heat on melting and
   gets hotter.
3. *Weak from the solidus on.* The crust begins to flow after 24 million years instead of 34. After 40 million years
   33 km of it are weaker than 10²⁰ Pa s instead of 7, and the edge gets 650 km instead of 200.
4. *A cut at 0.2.* Section 4 stays as it is, because its two times are those at which the melt fraction passes 0 and
   0.15, and the cut comes later. Section 7 changes, from 580 to 285 km after 60 million years. The rule for the
   weakening ends at 0.3, and the melt no longer gets there.

## T17

1. *Sediment in the troughs.* Without the force the basement goes from 3.9 to 5.9 km, and after 16 rounds nothing
   changes any more. With the force of the belt it never stops: every filling makes the troughs deeper and wider.
   The mantle has to be pushed out from under sediment now, not from under air, so what brings the plate back is
   weaker. It folds under 41 TN/m instead of 74, and the belt pushes with 55. In nature the rivers run out of
   sediment, or the plate breaks.
2. *A slab taken away.* Yes. 18 % of the hole is left.
3. *`THETAS` with 0.7.* −0.43, 0.64 and −0.16, in the formula and in the model. The negative ones mean that the
   surface is lower than before the slab was laid on it. A real slab cannot get there, because it moves so slowly
   that nothing carries it past its resting point.
4. *The belt as it grows.* It does not fall. The fit gives 19 km after 1, 2, 4 and 8 million years. What changes is
   the part of the new crust that stands on top of the plate, from 0.83 to 0.66.

## T18

1. *The coldest plate, pulled.* Stiffer. Pulled rock breaks at a third of the stress, so more of the plate breaks
   before it creeps, in layers of 17, 17 and 23 km instead of 15, 17 and 18. The envelope says 28 km instead of 24,
   and the fit to the surface 32 instead of 26.
2. *Twice the room.* The swells stay where they are, about 155 km from the middle. A second trough appears beyond
   them, 280 km out and one kilometre deep. From crest to crest and from trough to trough the waves measure 210 to
   250 km, and the formula gives 280.
3. *Crust of 45 km.* The curve rises above one between 440 and 600 °C, up to 1.3. A model at 525 °C is pushed with
   86 % of what folds its plate, and it does not fold. The fit gives 26 km where the envelope said 19. The plate is
   stiffer than its strength at the start would have it.

## T19

1. *A younger plateau.* Nearly all of it, 28 km of 31. The front of the root gets 88 km with weakening and 60 km
   without, instead of 99 and 67. There is less melt, but still enough for a weak channel.
2. *A floor of 10²⁰.* The two in front of a cold lowland do not notice, and the one at 700 °C hardly. In front of
   the hot lowland the melt loses nearly all of its effect: the front gets 70 km with it and 62 without. Molten
   crust is weaker than 10²⁰ Pa s, and the floor hides that.
3. *Half the timestep, and a finer mesh.* The front gets 101 and 100 km instead of 99. So the numbers of section 4
   are good to about 2 %, and the 30 km between the two hot models are real.
4. *A pull.* Yes. It stretches: 98 % of the 20 km go into the plateau, whose crust is weak, and none into the
   lowland. The surface is at 5.0 km after 4 million years instead of 6.3, and the crust under it has lost 8 km.
5. *Larger and for longer.* After 12 million years the margin is 183 km wide, twice that of section 4, and the front
   of the root has gone 194 km. The flow has slowed from 1.6 cm/yr after 4 million years to 0.5. The flatter the
   margin, the less there is to drive it.

## T20

1. *A smooth wall.* The sand is 2.9 high at the wall instead of 2.3. From a distance of two thicknesses on, the
   difference is no larger than the bumps of the surface.
2. *A sheet that dips.* The theory gives 3.7° from the horizontal and 9.7° from the sheet. The model makes 10.5° ±
   0.2°, steeper than the theory by the same few per cent as in section 5.
3. *Stronger and weaker sand.* Cohesion makes the wedge flatter, 3.4° instead of 3.7°, and so does a friction angle
   of 40°: 2.6°. With 20° it gets steeper, 5.3°. The stronger the sand, the flatter the wedge, since a wedge has to
   be just steep enough to break.
4. *Salt.* The critical slope is a third of a degree. After a pull of 20 the wedge is 83 long and half a thickness
   high, and the box has to be about 105 long. With a layer of 2 km that would be a belt 170 km wide and one
   kilometre high.
5. *Twice the rain.* The front retreats. The length goes from 13.5 to 10.2, half of it within three units of time,
   as the theory has it (14.6 to 10.3). The slope dips by 0.2° and comes back.

## T21

1. *A crust that makes less heat.* The rifts stay weak for 44 to 68 million years instead of 13 to 19. The rift
   itself ends up about as strong as before, 66 TN/m instead of 58. The plate around it is colder and takes 55 TN/m
   instead of 23, so there is more to catch up with.
2. *Pushed after 15 and after 30 million years.* The empty, healed rift takes up 26 % when it is pushed at once, 14
   % after 15 million years and 8 % after 30. An even share would be 30 %. By the time the clock says that it has
   caught up, it has lost half of what it had.
3. *A valley filled to the brim.* After 100 million years 16.9 TN/m, as much as at once, 17.4, and half of what the
   emptier valley takes. The sediment is seven times as much, and it is upper crust, which makes heat. The plate
   under it does not get colder any more.
4. *More room.* It is. It takes up 5 % where an even share is 20. The roots at the walls have gone: the crust there
   gets 36 km thick and not 41, and the thickest crust stands half-way between the old rift and the walls. They
   belonged to the box.

## T22

1. *Other noise.* At 3 × 10⁵ every run has a net of cold sheets at the top, one of hot sheets at the base and
   columns half-way, and the heat flow lies between 13.7 and 14.7. Where the columns stand, and how many there are,
   is different each time. At 10⁵ the sheets are still whole at mid-depth. The seeds 2 and 3 make rolls there, long
   hot and cold sheets side by side. The others make cells.
2. *A hot floor under the layered mantle.* The floor brings half of the heat, 5.6 of 11.4. But the hot rock rises in
   walls, as if it filled the gaps that the cold sheets leave. Only in three places, where such walls meet or end,
   does it look like a plume under the surface.
3. *A soft layer.* Neither. In the mantle with one viscosity there are 13 cold drops and short sheets instead of 18
   drops, and the strongest wavelength gets shorter, 0.6 depths instead of 0.8. What makes wide cells in section 5
   is the stiff lower mantle, and not a soft layer above it.
4. *The onset.* At 640 the flow dies away, at a rate of 0.4. At 680 it grows at a rate of 0.5. At 657.5 it stays as
   it is, to 2 % over a time of 1.5.

