# Can rainfall, terrain and rivers explain unusual flooding in Thailand?

**Thanawich (Ice) Bupphaves** · CLMT 5120 Machine Learning and AI for Climate Science and Solutions · Columbia University · Fall 2026

Paper: [`paper/Bupphaves_Thailand_flood_paper.pdf`](paper/)

**Reading order for the notebooks:** start with [04 · main analysis](notebooks/04_main_analysis.ipynb), which holds both main results. Then [08 · the September 2026 floods](notebooks/08_september_2026_floods.ipynb), which tests the same ideas outside the study area, and [05 · stress tests](notebooks/05_stress_tests_and_extensions.ipynb), which tries to break the main results. [06](notebooks/06_fair_label.ipynb) checks the flood label, [07](notebooks/07_paper_figures.ipynb) makes the figures, and [00 to 03](notebooks/) download the data and build the label and inputs.

---

**Contents**

- [1. The project in brief](#1-the-project-in-brief)
- [2. The data](#2-the-data)
  - [2.1 What data I have](#21-what-data-i-have)
  - [2.2 How the data become the model table](#22-how-the-data-become-the-model-table)
- [3. What I test](#3-what-i-test)
  - [3.1 How a model is scored](#31-how-a-model-is-scored)
  - [3.2 How the model's settings are chosen (validation)](#32-how-the-models-settings-are-chosen-validation)
  - [3.3 Test 1 · a new season](#33-test-1--a-new-season)
  - [3.4 Test 2 · a new place](#34-test-2--a-new-place)
  - [3.5 Test 3 · the September 2026 floods](#35-test-3--the-september-2026-floods)
  - [3.6 Following the example square through the tests](#36-following-the-example-square-through-the-tests)
  - [3.7 Other choices I made, and why](#37-other-choices-i-made-and-why)
- [4. Key results](#4-key-results)
- [5. What changed since the proposal](#5-what-changed-since-the-proposal)
- [6. Data details and how the label is built](#6-data-details-and-how-the-label-is-built)
- [7. The notebooks](#7-the-notebooks)
- [8. How to reproduce](#8-how-to-reproduce)
- [9. Repository layout](#9-repository-layout)
- [10. Limitations](#10-limitations)
- [11. Use of AI tools](#11-use-of-ai-tools)
- [12. References](#12-references)

## 1. The project in brief

In late September 2026, about 320 mm of rain fell on Bangkok in three days, close to what the city normally gets in the whole of September. Bangkok declared all 50 of its districts a disaster zone. By early October the floods had affected more than 3 million people in over 20 provinces, and about 60 people had died ([AFP via Cambodianess, 7 Oct 2026](https://cambodianess.com/article/thailand-floods-death-toll-rises-to-60-since-mid-september); [The Nation, 12 Oct 2026](https://asianews.network/?p=307121)). I'm from Thailand, and I wanted to see what satellite flood maps and machine learning can, and cannot, tell us about floods like these.

Every rainy season, floods in Thailand come back to the same places: the low river plains of the Chao Phraya in the centre and the Chi and Mekong in the northeast. So if you want to know where it will flood this year, the best first guess is simply where it flooded before. Any machine learning model has to beat that guess to be useful.

In this project, **a season** means one year's rainy season, and I have three: **2024, 2025 and 2026**. In each one I look at the same weeks, 4 August to 21 October, when most flooding happens (details in section 2.1).

I asked two questions that the old flood maps cannot answer on their own:

1. **A new season.** In a given rainy season, how much more or less does each 5 km square flood than it usually does? Can rain, terrain and river information explain that difference?
2. **A new place.** For an area with no flood maps at all, can the same information tell where water will collect? To test this, I hide one region's flood maps from the model, train it on the other regions, predict the hidden region, and then compare with the maps I hid.

The second question matters because the satellite flood maps I use cover only about a quarter of Thailand (23%) well enough to study: the central plain, the lower north and the northeast. The places hit hardest in September 2026, Bangkok and the east, are not in my study area. They flooded a lot in 2026 but hardly at all on the 2024 and 2025 maps, so I can't tell whether they were dry in those years or just not photographed (see Limitations). My main models were never trained or tested on them; notebook 08 tests them separately.

**What I found:**

- **A new season: no.** With only three seasons of flood maps, a square's own flood history beat every model I tried. In 2026, a season that flooded less than usual, the models did look slightly better. But simply taking the old flood maps and scaling them down by 10% does just as well, so the rain and terrain inputs added nothing that one number couldn't.
- **A new place: a qualified yes.** I split the study area into four regions along river-basin lines (map below). Each time I trained on three regions and tested on the fourth, a random forest beat the best simple guess. The gain is modest, and it is statistically clear in two of the four regions.
- **The September 2026 floods: history couldn't have warned, terrain partly could.** Bangkok and the east are outside the study area, so I tested them separately (notebook 08). A model built on flood history predicted almost nothing, because the 2024 and 2025 maps show no floods there. A model built on terrain and rivers pointed to the eastern flood zone well, but also predicted heavy flooding in Bangkok, where the maps show almost none. Satellites did pass over Bangkok right after the storms, yet the maps show flooding only in its eastern farmland, nothing in the inner city where the news reported floods. So the maps most likely miss city flooding: radar struggles to see water between buildings, and street flooding drains within a day or two.

Negative results are part of the answer here: knowing that three seasons are not enough, and why, tells us what data Thailand would need next.

![Map of Thailand showing the study area in four colours, one per test region, with the rest of Thailand in grey and the places hit hardest in September 2026 marked in red](figures/study_area_map.png)

The coloured squares are the only places the models were trained on. Grey parts of Thailand, including Bangkok, the east and the whole south, were never used for training. Bangkok and the east (red crosses) are tested separately in notebook 08.

The rivers named in this README are shown below. The central plain (R1) is the Chao Phraya basin, fed by the Ping and the Nan from the north; the northeast drains through the Chi and the Mun into the Mekong, which forms the border with Laos.

<img src="figures/readme_rivers_map.png" alt="Map of Thailand's big rivers, from HydroRIVERS, with the study area shaded in light blue" width="560">

---

## 2. The data

### 2.1 What data I have

Five free datasets, all cut to the same 5 km grid. The flood maps are the answers the model learns from; the other four describe the places and the weather.

| Data | What it tells the model | Where it comes from |
|---|---|---|
| Flood maps | Where water was seen, 236 satellite passes | GISTDA (Thailand's space agency), mostly Sentinel-1 radar |
| Daily rain | How much rain fell, on the square and upstream | CHIRPS v3 |
| Rivers and basins | How far the nearest river is, and which way the water drains | HydroSHEDS |
| Elevation | How low and flat the land is | Copernicus 30 m elevation model |
| Permanent water | Rivers and lakes, removed so they don't count as floods | JRC Global Surface Water |

A season is one year's rainy season: 2024, 2025 or 2026. Inside each season I use the same dates, so the three seasons are compared fairly:

| Dates inside each season (same every year) | What I use from it | Why |
|---|---|---|
| **1 May – 3 Aug**: before the flood window | Rain only: 2 inputs, the rain that fell on the square and the rain that fell upstream in this period | Rain early in the monsoon fills soils, rivers and reservoirs, which makes later floods more likely |
| **4 Aug – 21 Oct**: the flood window | The flood maps (the label) and rain inside the window (the other rain inputs) | Most flooding happens in these weeks, and every season has satellite passes in them |
| **24 – 27 Sep 2026** only | Nothing extra; it falls inside the 2026 flood window | The storms that flooded Bangkok and the east, tested in Test 3 |

The flood window ends on 21 October because that is the last date with satellite passes in all three seasons.

### 2.2 How the data become the model table

![How the five datasets become the label and the 23 inputs of the model table](figures/readme_data_flow.png)

Each row is one 5 km square in one season. The 23 inputs come from three of the datasets:

| Group | From | Inputs | What they measure | Changes each season? |
|---|---|---|---|---|
| Rain at the square | CHIRPS | 9 | Rain before the window and inside it, rain in August, September and October, the wettest 1, 3 and 7 days, and the number of days with at least 20 mm | Yes |
| Rain upstream | CHIRPS + HydroBASINS | 3 | Average rain over everything that drains into the square, before and inside the window, and how much of that upstream area the rain data covers | Yes |
| Rivers | HydroSHEDS | 5 | Distance to the nearest river, to a medium river (draining at least 1,000 km²) and to a big one (at least 10,000 km²), how big the nearest river is, and how much area drains through the square | No |
| Terrain | Copernicus 30 m elevation | 6 | Average and lowest elevation, how hilly and how steep the square is, how much of it is flat low ground, and how high it sits above the lowest ground within about 12 km | No |
| **Total** | | **23** | | |

The full list, with units, is in `results/feature_dictionary.csv`. Flood maps are not an input: they are only used to build the label and, in Test 1, the "usual" flood history (one extra input, the 24th).

**What one row looks like.** Here is a real one: a square near Ayutthaya, on the Chao Phraya plain in region R1 (the black star on the map at the top), in the 2026 season. In plain words, the model sees a low, very flat square right next to Thailand's biggest river, after a September with about 470 mm of rain, and has to guess how much of it was underwater.

| Group | Input | Value |
|---|---|---|
| Rain at the square | Rain before the flood window (1 May – 3 Aug) | 475 mm |
| | Rain inside the flood window (4 Aug – 21 Oct) | 695 mm |
| | Rain in August / September / 1–21 October | 129 / 470 / 98 mm |
| | Wettest 1 day / 3 days / 7 days | 66 / 147 / 216 mm |
| | Days with at least 20 mm | 8 |
| Rain upstream | Rain over everything that drains into the square, before / inside the window | 521 / 494 mm |
| | Share of that upstream area covered by the rain data | 100% |
| Rivers | Area draining through the square | about 121,000 km² (the Chao Phraya) |
| | Distance to the nearest river / a medium river / a big river | 4.3 / 4.3 / 4.3 km (the nearest river is the big one) |
| | Size of the nearest river (area draining into it) | about 121,000 km² |
| Terrain | Average elevation / elevation of its lowest 5% | 4.4 / 2.9 m |
| | How much the height varies inside the square | 1.4 m |
| | Average slope | 0.3° (almost flat) |
| | Share of the square within 2 m of its lowest ground | 73% |
| | Height above the lowest ground within about 12 km | 2.7 m |
| **Label (the answer)** | **Flooded fraction in 2026** | **0.40** (40% of the square underwater) |

The label is a fact, not a prediction: it's what GISTDA's satellite maps showed. During a test the model never sees it; it's only used afterwards to check the model's guess (section 3).

A square in the hills would look very different: hundreds of metres of elevation, steep slopes, far from big rivers, and a label close to 0.

## 3. What I test

Every test works the same way: **hide some flood maps from the model, let it predict them, then check the predictions against the maps I hid.** The three tests differ in what they hide:

![The three tests: a new season, a new place, and the September 2026 floods, each followed by the stress tests](figures/readme_three_tests.png)

| | Test 1 · a new season | Test 2 · a new place | Test 3 · the September 2026 floods |
|---|---|---|---|
| Question | Can rain, terrain and rivers explain how a season differs from usual? | Can they tell where water collects in a place with no flood maps? | What could the models have said about the worst floods of 2026? |
| Hidden from the model | One season | One region | Bangkok and the east in 2026 |
| Has to beat | Usual | The best simple guess | Both |
| Notebook | 04 | 04 | 08 |

Sections 3.1 and 3.2 explain two things all three tests share: how a model is scored, and how its settings are chosen. Sections 3.3 to 3.5 then go through the tests one by one.

### 3.1 How a model is scored

The GISTDA maps are the answer key. Every prediction is checked against them and gets an error score, and that includes the predictions of a few simple guesses, the **baselines**. A baseline is a rule anyone could apply without machine learning, so the model only counts as useful if its error is smaller than the baseline's.

| Baseline | What it predicts for a square | Used in |
|---|---|---|
| **Usual** | The square's own flooding in the other seasons (its flood history) | Test 1, and one version of Test 3 |
| Never flooded | 0 everywhere | Tests 2 and 3 |
| One constant | The average flooding in the training data, the same everywhere | Tests 2 and 3 |
| Elevation only | A straight line: lower squares flood more | Tests 2 and 3 |

Usual is the strongest of these, but it needs flood history, so it can't be used where the model is supposed to have no maps (Test 2). There I compare the model with the **best simple guess**: whichever of the other three does best in that region.

I kept the baselines simple on purpose, so that beating them shows what the model really adds. I used elevation alone because "low land floods" is the most obvious rule for flooding. Rain, rivers and the other inputs are left to the models: the random forest uses all 23 of them, and so does ridge regression, but only as a straight-line combination.

### 3.2 How the model's settings are chosen (validation)

Before a model learns anything, I have to tell it a few things. A random forest works by sorting the training squares into groups that look alike, for example "low, flat, close to a big river, wet September", and its prediction for a new square is the average flooding of the group that square falls into. The main setting is the smallest number of squares one group is allowed to have. With groups as small as 5 squares it learns fine details, but it may just memorise the training data. With groups of at least 200 it only learns broad patterns, but it may miss real ones. I try 5, 20, 50, 100 and 200 and let the data decide. For ridge regression the equivalent setting is how strongly the straight-line fit is held back.

I can't use the hidden maps to decide, or I would be tuning the model to the answer key. So I hold back one more piece, the **validation data**, from inside the training data, and choose the setting there. In every round of every test this happens in three steps. Here they are for the round of Test 1 that hides 2026:

![Three steps: lock away 2026, try each setting on 2024 and 2025 by learning on three regions and checking on the fourth, then retrain and predict 2026 once](figures/readme_validation.png)

In that round the forest ended up with groups of 200 squares, the broadest setting. In Test 2 the same steps run on the three training regions (learn on two, check on the third), and in Test 3 on the four study regions.

### 3.3 Test 1 · a new season

I train on two seasons and predict the third, three times, so every season gets a turn as the test.

![Test 1 grid: 2024 and 2025 are used for training and 2026 is hidden](figures/readme_test1.png)

- **The model sees:** the 23 inputs plus **usual**, the square's flooding in the training seasons (24 columns). It predicts how much more or less the square floods than usual, and adding that to usual gives its final prediction (see 3.7).
- **Size:** 7,948 training rows (2 seasons × 3,974 squares) and 3,974 test rows.
- **It has to beat:** usual.

### 3.4 Test 2 · a new place

I hide one of the four regions, train on the other three in all seasons, and predict the hidden one, four times, so every region gets a turn.

![Test 2 grid: regions R2, R3 and R4 are used for training and R1 is hidden in all three seasons](figures/readme_test2.png)

- **The model sees:** the 23 inputs only. The hidden region is supposed to have no flood maps, so there is no flood history.
- **The 10 km gap:** squares right next to each other flood together, so a training square just across the border would give the answer away. When a region is hidden, I also remove every training square within 10 km of it. It's like moving desks apart in an exam. Notebook 05 widens the gap to 25 and 50 km, and the result still holds.
- **Size:** 7,557 to 10,356 training rows, depending on which region is hidden, and 1,125 to 4,215 test rows.
- **It has to beat:** the best simple guess.

### 3.5 Test 3 · the September 2026 floods

Bangkok and the east flooded badly in September 2026, but they are outside my study area, so the main tests never touched them. Here I train on the study area and predict them, and GISTDA's 2026 maps of those places are the answer key.

![Test 3 grid: the four study regions in all seasons are used for training, and Bangkok and the east in 2026 are the test](figures/readme_test3.png)

- **The two readings of the empty maps:** the 2024 and 2025 maps show almost no flooding there, and I can't tell whether those places were dry or just not photographed. So I run the test both ways: once treating the empty maps as dry (flood history of about 0, so the model is compared with usual), and once ignoring them (no history, compared with the best simple guess).
- **Size:** 11,871 training rows and 925 test squares in 2026.

### 3.6 Following the example square through the tests

Here is what the models predicted for the square near Ayutthaya from section 2.2, which is in region R1. Its Test 2 numbers come from the round where R1 was hidden.

| | 2024 | 2025 | 2026 |
|---|---|---|---|
| What the maps showed (the answer) | 0.32 | 0.27 | **0.40** |
| Test 1: usual (average of 2024 and 2025) | | | 0.30 |
| Test 1: random forest, trained on 2024 and 2025 | | | 0.26 |
| Test 2: random forest, region R1 hidden | 0.13 | 0.12 | 0.09 |

Both tests predicted too little for this square. In Test 1 the forest was further off than simply using usual. In Test 2, with no flood history, it recognised flood-prone land but badly underestimated how much: this square floods more than 97% of the squares in the study area. It's only one square; section 4 shows how the models did across all of them.

### 3.7 Other choices I made, and why

- **Predicting the difference from usual in Test 1.** Floods come back to the same places every year, and the old maps already show where. So in Test 1 I ask the model how much more or less each square floods than usual. For the Ayutthaya square, usual was 0.30 and 2026 was 0.40, so the model should predict +0.10. Its answer is then added back to usual, so the final prediction is a flooded fraction again, and that is what gets scored against the maps.
- **No latitude or longitude as inputs.** With them a model can memorise places instead of learning from rain and terrain, and that wouldn't carry over to a new region.
- **Regions drawn along river basins.** Water mostly stays inside its own basin, so basins split the map more cleanly than boxes or circles would.
- **Every round reported on its own.** With 3 seasons and 4 regions, one average would hide more than it shows.
- **Simple models first.** With 11,922 rows and only 3 seasons, ridge regression and a random forest are the honest choice. Gradient boosting and a small neural network are tried as checks in notebook 05.
- **Stress tests.** In notebooks 05 and 06 I change one thing at a time (another model, a wider gap, other region shapes, a fairer flood label, other random seeds) and check that each result still holds.
- **Why a random split would be wrong.** The same random forest has an error of 0.060 with a shuffled random split but 0.092 when whole regions are hidden. A random split would have made it look about a third better than it is.

## 4. Key results

**Skill** = 1 − (model's squared error ÷ reference's squared error). 0 means no better than the reference, 1 is perfect, and below 0 is worse. RMSE is the typical error in flooded fraction (0.05 = 5% of a square).

For example, in 2026 usual had an RMSE of 0.072 and the random forest 0.067. Skill = 1 − (0.067² ÷ 0.072²) ≈ +0.12, so the forest removed about 12% of usual's squared error.

The reference always follows one rule: **the best guess I could make without the model.** For a new season that is usual (the square's own history). For a new region there is no history, so it is whichever simple guess does best there: the elevation line or "never flooded". Beating a weak guess by a lot is easy; beating the best one is the real test.

### 4.1 Test 1 · a new season (reference = usual)

| Held-out season | Usual, RMSE | Best model, RMSE | Skill of best model |
|---|---|---|---|
| 2024 | **0.050** | ridge 0.054 | −0.14 |
| 2025 | **0.055** | ridge 0.063 | −0.34 |
| 2026 | 0.072 | **forest 0.067** | +0.12 |

In 2024 and 2025 nothing beats usual. In 2026 the forest wins, but simply scaling usual down by one number learned from the training seasons (×0.90) does exactly as well (+0.12). The forest's small gain came from moving some water to the right places (notebook 05, Step 2), but a single number that knows nothing about rain matches it, so I can't claim the models learned how rain shapes a season.

There is also a climate reason. 2024 was a neutral year, 2025 turned towards La Niña, and 2026 had a very strong El Niño. When 2026 was held out, the models had to predict an El Niño season after training on two seasons without one.

**Where the season model wins and loses.** To see what is behind these numbers, I split the squares into the three kinds my proposal named (RMSE for 2024 / 2025 / 2026, random forest against usual):

| Kind of square | Usual | Random forest | What happened |
|---|---|---|---|
| Squares that usually flood: how big is the flood this time? | 0.118 / 0.129 / 0.163 | 0.138 / 0.159 / 0.153 | Worse in 2024 and 2025, slightly better in 2026 |
| Surprise floods: flooded this time but usually don't (118 / 239 / 146 squares) | 0.124 / 0.113 / 0.184 | 0.101 / 0.104 / 0.171 | A little better every season, but still far too low: on average about 0.06 / 0.08 / 0.14 less flooding than happened |
| The whole 2026 season, whose pattern shifted | 0.072 | 0.067 | Better, but scaling usual down by one number does just as well |

The same shows up if the model is used to flag squares in 2026. Flagging every square with at least 5% predicted flooding caught 288 of the 430 squares that flooded (67%), and about half of its 589 flags were false alarms. Flagging the squares that flooded before catches almost the same: 284. So where a place has a flood history, the history already does the job, and the model's rain inputs don't add much. The model's value is in places with no history, which is what Test 2 and Test 3 look at.

### 4.2 Test 2 · a new place (reference = the best simple guess in that region)

| Held-out region | Best simple guess, RMSE | Ridge, RMSE (skill) | Random forest, RMSE (skill) | Forest's 95% range |
|---|---|---|---|---|
| R1 central plain and lower north (1,405 squares) | elevation 0.167 | 0.150 (+0.20) | **0.144 (+0.26)** | +0.22 to +0.28 |
| R2 western northeast (946 squares) | never flooded 0.032 | 0.036 (−0.22) | **0.028 (+0.26)** | −0.03 to +0.38 |
| R3 northern edge, along the Mekong (375 squares) | elevation 0.058 | 0.057 (+0.04) | **0.052 (+0.21)** | +0.14 to +0.42 |
| R4 eastern northeast (1,248 squares) | never flooded 0.054 | 0.057 (−0.12) | **0.047 (+0.23)** | −0.53 to +0.42 |

The forest is better than the best simple guess in every region, by a similar amount, and better than ridge in every region too. Ridge, with the same 23 inputs, only wins in R1 and barely in R3, and loses in R2 and R4. Those two regions are mostly dry with a few wet spots: ridge can only draw a straight line, so it spreads a little flooding over every square, while the forest can learn "dry, except in these low spots near rivers". So the gain comes from how the forest combines the inputs, not just from having them. The last column shows how sure each result is. After the final model has made its predictions, I keep them fixed, cut the region into 50 km × 50 km pieces of the map, rebuild the region 1,000 times from randomly chosen pieces, and recompute the forest's skill each time. The range is where the middle 95% of those results fall. The picture below shows what one "piece" is: R1 cut into 31 pieces, each up to 10 × 10 of my 5 km squares. I use pieces instead of single squares because neighbouring squares flood together, so they are not really separate pieces of evidence.

<img src="figures/readme_r1_pieces.png" alt="Region R1 cut into 31 pieces of 50 km × 50 km" width="360">

The range stays above zero in R1 and R3, so the forest's win there is solid. In R2 and R4 it crosses zero, because a few pieces hold most of the flooding, so the forest probably wins there but the data can't prove it. This step doesn't retrain the model or change its settings; it only checks how much the final score depends on which places happen to be in the region.

I chose 1,000 rebuilds because that is enough for the range to settle. With only 100 the edges move a little each time I run it (the top of R1's range went between 0.276 and 0.284). With 10,000 the R1 range is the same as with 1,000, about +0.22 to +0.28. More rebuilds don't make the range narrower; they only make its edges steadier. I also checked that 50 km isn't a lucky choice: with 25 km and with 100 km pieces, R1 and R3 still stay above zero and R4 still crosses it (notebook 05, Step 3c). And the forest's own randomness doesn't matter either: retrained from five different random starts, its skill in each region moves by 0.04 at most (notebook 05, Step 9).

The forest relies mostly on terrain: how high a square sits above the lowest nearby ground, how much flat low land it has, and how far it is from a medium-sized river.

![Skill in every held-out test](figures/paper_fig3_skill_by_fold.png)

The figure shows every model in every round. Panel B uses the same reference as the table, and the black line on each forest bar is its 95% range. Boosting with physics rules (a stress test from notebook 05) does about as well as the forest; ridge falls below the simple guess in R2 and R4.

### 4.3 Test 3 · the September 2026 floods (notebook 08)

Bangkok and the east are outside the study area, so I tested them separately: 925 squares that GISTDA photographed well in 2026, of which 278 were at least 5% flooded. I tried both ways of reading the empty 2024 and 2025 maps.

| | Average flooded fraction, 2026 | Flooded squares caught (of 278) | False alarms |
|---|---|---|---|
| What GISTDA saw | 0.102 | | |
| **A new season**, treating the empty 2024–25 maps as dry | 0.017 | 42 | 0 |
| **A new place**, trained on the study area, no flood history | 0.183 | 277 | 198 |

![Observed 2026 flooding around Bangkok and the east, next to the two models' predictions](figures/fig_sep2026_zone.png)

- **Flood history could not have warned about it.** With no floods on the 2024 and 2025 maps, the season model predicted almost nothing, even though September 2026 was far wetter there (the wettest 3 days: about 139 mm against 85 mm in the earlier years).
- **Terrain and rivers pointed to the right places in the east.** In the eastern provinces, where most of the flooding was, the new-place forest matched the observed amount closely (0.112 against 0.103) and beat the best simple guess clearly (skill +0.69, 95% range +0.32 to +0.76). This doesn't depend on the model having seen 2026 elsewhere: trained on 2024 and 2025 only, it still scores +0.68 there (95% range +0.23 to +0.78).
- **But it also flagged Bangkok and the low delta around it, which the maps show as almost dry** (Bangkok observed 0.011, predicted 0.31). I checked whether the satellites simply looked on the wrong days. They didn't: GISTDA mapped flooding in Bangkok on 27 September and in nine more passes between 2 and 20 October, right after the storms. But every flooded sub-district on those maps is at least 18 km from the city centre, most of them 25 to 43 km out in the eastern farmland, and none closer in, while the news reported flooded streets and markets in inner districts such as Bang Kapi. So for the city itself the maps, not the model, are most likely wrong: radar struggles to see water between buildings, and street flooding drains within a day or two, before two passes see it. Bangkok's dikes and pumps, which help that water drain fast, and a delta lower than almost any land in the training data, probably add to the gap.

So a terrain-based model could have pointed to the eastern flood zone that had no flood history at all, but it can't tell where people manage the water, and it would raise many false alarms there.

### 4.4 What this means

Putting the three tests together:

| Situation | What to use | Evidence |
|---|---|---|
| A place with a flood history, next season | The history ("usual"). The model doesn't beat it, and catches the same floods | Test 1 |
| A flood-prone plain with no flood maps | Terrain and rivers. They beat the best simple guess by about +0.2 to +0.26 | Test 2, and the east in Test 3 |
| A city or a heavily managed area | Neither on its own. Terrain flags it, but dikes and pumps change where the water goes | Bangkok in Test 3 |

So the model is most useful as a **first screen for flood-prone places that have never been mapped**: it ranks them by risk from terrain and rivers alone. It is not a warning tool for next season, because it misses floods in normally dry places, and a low prediction in a rarely photographed area does not mean the area is safe. It may only mean nobody looked.

What would make it better, in order of how much I think it would help:
1. **More seasons**, covering both El Niño and La Niña years. With three seasons the model sees only two examples of how a season's rain turns into flooding. Sentinel-1 radar goes back to 2015, but any new maps would need checking against GISTDA's first.
2. **Daily river levels** from Thai gauging stations, so the model sees how full the rivers are, not just how much rain fell.
3. **Reservoir release and gate records**, so managed areas like the central plain and Bangkok can be modelled.

A more complex model is not on this list. Boosting does about as well as the forest, and a small neural network does worse and changes a lot from one random start to the next (notebook 05). With three seasons, the limit is the data, not the method.

---

## 5. What changed since the proposal

The question, the label and the validation plan are the same as in my proposal. A few details changed while I built it:

| In the proposal | In the final project | Why |
|---|---|---|
| 376 flood map files, July 2024 to October 2026 | 377 files in the frozen download of 14 November 2026; 236 of them fall in the 4 Aug – 21 Oct window | GISTDA's archive keeps growing, so I froze the download on 14 November 2026 and saved the file list. Only passes inside the window are used |
| Rainfall from 1 May to 30 September (459 days) | 1 May to 21 October (522 days) | The flood window runs to 21 October, so rain had to cover the same days |
| River network from MERIT Hydro (planned, not yet tested) | HydroSHEDS: HydroRIVERS and HydroBASINS | HydroSHEDS gives rivers and nested river basins in one consistent set, and the basins were needed to draw the four test regions |
| Roughly 4,000 squares in northern, central and northeastern Thailand | 3,974 squares, about 23% of Thailand | Same rule (at least 5 looks in every season), now counted exactly |
| First check: "never flooded" 0.108 / 0.124 / 0.098 and "average of the other seasons" 0.050 / 0.055 / 0.071 | 0.108 / 0.124 / **0.100** and 0.050 / 0.055 / **0.072** | Notebook 02 reproduces the proposal numbers exactly from the earlier download. The frozen download adds some 2026 maps published after the proposal, which moves the 2026 numbers slightly. The conclusion is unchanged: usual cuts the error by more than half in 2024 and 2025 |
| Permanent water fraction as an input | Used only to clean the label (permanent water is subtracted), not as an input | The river-distance and terrain inputs already describe where rivers and lakes are |
| Extension: a two-step model (flood or not, then how much) | Built step 1, the probability that a square floods, with warning thresholds set by the cost of a miss. Step 2 (how much) is covered by the main models | For warnings, the yes-or-no question is the one that matters |
| A model could support flood planning and early warning | The region result could help as a first screen for unmapped flood-prone areas; the season models should not be used for warnings | This is what the results showed |

## 6. Data details and how the label is built

| Data | Source | Used for |
|---|---|---|
| Flood extent maps (mostly Sentinel-1 radar): 57 / 97 / 82 passes in the 2024 / 2025 / 2026 windows | [GISTDA](https://disaster.gistda.or.th/), Thailand's space agency | The label |
| Daily rainfall, CHIRPS v3 (0.05°, about 5 km), 1 May – 21 Oct | [Climate Hazards Center, UCSB](https://data.chc.ucsb.edu/products/CHIRPS/v3.0/) | Rain inputs, and the 5 km grid itself |
| Rivers (HydroRIVERS) and basins (HydroBASINS levels 4, 5, 6, 8) | [HydroSHEDS](https://www.hydrosheds.org/) | River distances, upstream rain, the four regions |
| Country outlines, Natural Earth 1:10m (public domain) | [Natural Earth](https://www.naturalearthdata.com/) | The study-area map only |
| Elevation, Copernicus DEM 30 m | [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/) | Terrain inputs |
| Permanent water, JRC Global Surface Water | [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/) | Removing rivers and lakes from the label |

All downloads were frozen on **14 November 2026**; the exact file lists are in `data_small/`.

**How the label is built (notebook 02).** Each satellite pass photographs only a strip of the country, so I turned the passes into one number per square and season:

1. Use the CHIRPS 0.05° grid (about 5 km), so rain and floods line up.
2. Split every square into 100 small cells of about 550 m.
3. A small cell counts as flooded in a season if **at least two passes** saw water there. One pass alone could be a radar error.
4. The flooded fraction of a square is the share of its 100 cells that flooded, minus the share that is permanent water.
5. Keep only squares photographed at least 5 times in every season: 3,974 squares, of which 1,391 flooded at least once.

---

## 7. The notebooks

To rerun everything, go in number order, since each notebook uses what the earlier ones saved. To read them, the order at the top of this README is quicker. Each notebook explains what it does and why as it goes, and after each result says what the numbers mean.

| # | Notebook | Input | What happens | Output | What it showed |
|---|---|---|---|---|---|
| 00 | `00_setup_check` | `config.py` | Checks packages, folders, free disk space and which raw data are present | Printed checks only | Environment and data are in place (377 flood maps, 522 days of rain) |
| 01 | `01_download_data` | Internet | Downloads GISTDA flood maps, CHIRPS rain and HydroSHEDS, and saves dated file lists | Raw data on `/data9`; file lists in `data_small/` | A frozen, documented copy of all data |
| 02 | `02_build_labels` | Flood maps, permanent water | Builds the flooded fraction per square and season (5 steps above); reproduces the proposal's baseline numbers | `data_small/labels.parquet` | 75–83% of squares stay dry each season; usual is a strong baseline (RMSE 0.050 / 0.055 / 0.071) |
| 03 | `03_build_features` | Labels, rain, rivers, terrain | Builds the 23 inputs and joins them to the labels | `data_small/model_table.parquet` | Terrain is closely linked to flooding (height above nearby ground: −0.54); local rain only weakly (+0.17) |
| **04** | **`04_main_analysis`** | `model_table.parquet` | Baselines; season and region hold-out; tuned ridge and random forest; 95% ranges from 50 km pieces of the map; flood/no-flood events; what the model learned | `results/`, `figures/` | **Both main results above**, plus the random-split demo (0.060 vs 0.092) |
| 05 | `05_stress_tests_and_extensions` | `model_table.parquet` | Tries to break the main results: matched history, what the 2026 gain is made of, other region maps and wider gaps, region error bars and the size of the map pieces behind them; then gradient boosting, a warning classifier, uncertainty bands, an "unusual weather" check, a small neural network stopped by region, and the forest with five random starts | `results/x1…x10` | Every main conclusion held. Uncertainty learned on two seasons does not carry over to a third. 20–62% of test squares had rain unlike anything in training |
| 06 | `06_fair_label` | Flood maps, labels | Rebuilds the label as if every cell had been photographed exactly 5 times, then reruns the key results | `data_small/labels_equalised.parquet`, `results/y1…y4` | Uneven satellite coverage does not change the conclusions |
| 07 | `07_paper_figures` | Saved results | Makes the six figures and two tables for the paper, plus the three README maps. No new analysis | `figures/paper_fig*.png`, `figures/study_area_map.png`, `figures/readme_rivers_map.png`, `figures/readme_r1_pieces.png`, `results/paper_table*.csv` | Paper figures |
| 08 | `08_september_2026_floods` | Flood counts and inputs on `/data9`, `model_table.parquet` | Tests Bangkok and the east, outside the study area, for 2026: a new place (no history, also a strict version with no 2026 data in training) and a new season (empty 2024–25 maps read as dry); checks which satellite passes looked at Bangkok after the storms | `results/z1…z5`, `figures/fig_sep2026_zone.png` | History could not have warned; terrain pointed to the eastern flood zone, but also flagged Bangkok and the delta, which the maps show as dry |

---

## 8. How to reproduce

### 8.1 Option A: quick check (about 20 minutes, no big downloads)

Notebook 04 and everything after it run from the small files already in this repo (`data_small/`, 11 MB).

```bash
git clone https://github.com/ThanawichBupphaves/thailand-flood-ml.git
cd thailand-flood-ml
python3.11 -m venv ~/flood-env
source ~/flood-env/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name flood-env --display-name "Python (flood)"
```

`requirements.txt` lists the packages; `requirements-lock.txt` has the exact versions I used, if you want to match my setup exactly.

Then open `notebooks/04_main_analysis.ipynb` in Jupyter, choose the kernel **Python (flood)**, and run all cells. Setting `FAST = True` at the top takes about 2 minutes instead of 20, with fewer bootstrap samples.

After that you can run 05, 06 (skip its Step 2, which needs the raw flood maps; its result is already saved) and 07 the same way.

### 8.2 Option B: full rebuild from raw data (several hours)

The raw data are too large for GitHub. On the class server (chopin) they are already on `/data9`, the server's shared data disk, at `/data9/CLMT5120/work/tb3203/flood_data`. Anywhere else, choose a folder with enough space and point the code to it:

```bash
export FLOOD_DATA_DIR=/path/to/flood_data
```

Then run the notebooks in order: **00 → 01 → 02 → 03 → 04 → 05 → 06 → 07 → 08**.

| Notebook | Approximate run time |
|---|---|
| 00 | under 1 min |
| 01 | about 30 min (downloads) |
| 02 | about 10 min |
| 03 | about 15 min |
| 04 | about 20 min |
| 05 | about 30 min |
| 06 | about 10 min |
| 07 | about 1 min |
| 08 | about 5 min (needs the internet once, for elevation) |

GISTDA's archive keeps growing, so a new download would include newer maps. To rebuild exactly what I used, notebook 01 reads the frozen file list `data_small/gistda_filelist_2026-11-14.json`.

---

## 9. Repository layout

```
thailand-flood-ml/
├── README.md              this page
├── requirements.txt       packages needed
├── requirements-lock.txt the exact versions I used
├── config.py              all paths and settings in one place
├── src/flood_utils.py     small shared helpers (scores, maps)
├── notebooks/             00 to 08, run in order
├── scripts/               long download jobs that can run in the background
│   └── readme_figures/    sources of the README diagrams (Graphviz and matplotlib)
├── data_small/            small committed files: model table, labels, dated file lists
├── results/               CSV tables behind every number in the paper
├── figures/               PNG figures
└── paper/                 the final paper (PDF)
```

---

## 10. Limitations

- **Only three seasons.** GISTDA's archive starts in July 2024. Each season test is one example, and the models see only two examples of how a season's rain relates to its flooding. The results should not be assumed to hold for other years.
- **The study area is only about a quarter of Thailand.** GISTDA publishes the flood outlines, but not where each satellite image was taken. So when a map shows no flood somewhere, I can't tell whether it was dry or simply not photographed. To be safe, I kept only places that appear on the maps at least 5 times in every season. That leaves the flood-prone plains of the centre, lower north and northeast, and leaves out Bangkok, the east and the south, including the places hit hardest in September 2026. So the "new place" result only applies to flood-prone plains like these.
- **Uneven satellite coverage.** 2025 was photographed about twice as often as the other seasons. Notebook 06 shows this does not change the conclusions, but squares that were photographed more still show slightly more flooding, and I could not fully separate the two: GISTDA does not publish the footprint of each image.
- **What the maps don't show.** Flood extent only, not depth. Flooding in cities is hard to see from radar. Very small floods are removed. A few 2026 passes are optical and can't see through cloud. Dam releases, gates, canals and pumping are not modelled, and the central plain is heavily managed.
- **Errors in the maps themselves** (for example wet rice fields read as floods) are not measured.

---

## 11. Use of AI tools

I used an AI assistant (Claude) to help write and debug the code and review my drafts. I ran every notebook and checked the results.

---

## 12. References

- GISTDA (Geo-Informatics and Space Technology Development Agency). Thailand flood monitoring portal, disaster.gistda.or.th. Accessed 14 November 2026.
- Funk, C., et al. (2015). The climate hazards infrared precipitation with stations: a new environmental record for monitoring extremes. *Scientific Data*, 2, 150066.
- Lehner, B., and Grill, G. (2013). Global river hydrography and network routing: baseline data and new approaches to study the world's large river systems. *Hydrological Processes*, 27(15), 2171–2186.
- Pekel, J.-F., Cottam, A., Gorelick, N., and Belward, A. S. (2016). High-resolution mapping of global surface water and its long-term changes. *Nature*, 540, 418–422.
- European Space Agency (2021). Copernicus Global Digital Elevation Model, GLO-30.
- Pedregosa, F., et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
- Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929.

Course: CLMT 5120, Prof. Daniel Westervelt, Columbia University, Fall 2026.
