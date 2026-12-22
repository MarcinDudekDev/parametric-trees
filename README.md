# parametric-trees

Give it a species and a seed, get a tree. The same seed always gives the same tree, another seed gives another one. It writes `.glb` files, the standard format which game engines and 3D editors read. I checked them with the Khronos validator and in Google's model-viewer.

![A path through a mixed wood in summer](docs/forest-summer.jpg)

I needed a forest for my game. The trees I had were cones on sticks, all the same one, just turned around. I looked at ready generators first. They are good, but they run in a browser, or miss the trees which really grow in Central Europe, or make far more triangles than I wanted. So I wrote a small one.

Leaves and bark are drawn by code too. There are no photos and no downloaded textures in here, so there is no asset license to think about.

## Use it

You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/MarcinDudekDev/parametric-trees
cd parametric-trees
uv run parametric-trees grow oak --seed 7                      # oak-7.glb
uv run parametric-trees grow birch --seed 3 --season autumn --lod 1 -o birch.glb
uv run parametric-trees sheet                                  # five trees of every species, one picture
uv run parametric-trees forest --season winter                 # the forest from the picture above
```

From Python:

```python
from parametric_trees import glb, grow

wood, foliage, info = grow("oak", seed=7, lod=0)
glb.save("oak.glb", "oak", wood, foliage, season="autumn")
```

`sheet` and `forest` need OpenGL. `grow` doesn't.

## Species

`oak`, `lime`, `hornbeam`, `birch`, `alder`, `pine` (Scots pine), `spruce` (Norway spruce). Each one in summer, autumn and winter.

![Five seeds of each species](docs/sheet-summer.jpg)

## Why two oaks look different

A species is about fifteen numbers: height, how many limbs, at what angle, how crooked, how much the twigs hang. They are all in one table, `SPECIES` in `trees.py`, so a new species is a new row (plus a leaf and a bark in `textures.py`).

Random noise on those numbers gives you the same tree with a different haircut. So every tree also gets a life story from its seed:

- a neighbour stood on one side and took the light, so the limbs there are shorter
- the trunk leans away from that neighbour
- some trees lost the top when they were young and went on with two or three stems
- some limbs broke off and left a stump
- age

![The same wood in autumn](docs/forest-autumn.jpg)

![And in winter](docs/forest-winter.jpg)

## Numbers

A near tree (`--lod 0`) has roughly 5,000 to 10,000 triangles, a young spruce around 2,000. `--lod 1` and `--lod 2` are lighter versions for the distance (an oak: 8,302, then 2,576, then 704). Python needs around 0.1 - 0.2 s for a near one. For a forest don't grow every tree: grow a few per species and draw them many times, turned and scaled. The pictures above use five per species.

## What is still bad

- pine sometimes forks into long thin parallel stems
- you can see a collar where a trunk forks, and there are no roots at the base
- alder looks too much like a conifer
- from very close you can see that a twig is a flat card
- no wind, no impostors for the far distance

## Credits

The stems follow the idea from [Creation and Rendering of Realistic Trees](https://courses.cs.duke.edu/fall02/cps124/resources/p119-weber.pdf) by Jason Weber and Joseph Penn (1995). Before writing it I read through [SeedThree](https://github.com/skyeshark/seedthree), [EZ-Tree](https://github.com/dgreenheck/ez-tree), [Cosmo Tree Gen](https://github.com/FrogCosmonaut/cosmo_tree_gen) and [Tree3D](https://github.com/JekSun97/gdTree3D), all MIT. No code or textures from them are used here, but if you want something bigger, look there.

## License

MIT. The trees you grow with it are yours.
