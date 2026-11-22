# Academic / benchmark food image datasets vs. our 73 Uzbek / Central Asian dish classes

Research date: 2026-11-22. Claims marked **[verified]** were checked live this session, through the HF datasets-server or HF API, the Kaggle public API, or GitHub/HF pages. Claims marked **[prior knowledge, not re-verified]** come from well-known literature and were NOT re-fetched this session. Check those before relying on them.

## Q1. Central Asian datasets: CAFD, its successors (CAFSD, FPB), and small Uzbek sets

### Takeaway
ISSAI (Nazarbayev University) has released two newer datasets after CAFD. **CAFSD** (2025) is a detection dataset with 239 classes. It covers about 50 of our 73 dish ids, often with the exact same id strings, and it adds many of our "non-CAFD" classes: borsch, olivie, pizza, hamburger, hot dog, cutlet, mashed potato, french fries, buckwheat, pasta, crepe, cakes, tea, fried fish, fried chicken. Its licence is permissive: CC-BY-4.0 on HF and MIT on GitHub. It is the single most valuable addition. You would crop its bounding boxes to get classification images. **FPB** (2025) has 138 Central Asian classes but is CC-BY-NC.

### Cited Findings
**CAFD (already used)**
- HF `issai/Central_Asian_Food_Dataset`: 42 classes. Splits are train 10,969, validation 2,735, test 2,698, about 16.4k images in total. **[verified]** via the datasets-server — [HF](https://huggingface.co/datasets/issai/Central_Asian_Food_Dataset). The class names map almost 1:1 to our ids: achichuk, airan-katyk, asip, bauyrsak, beshbarmak-w-kazy, beshbarmak-wo-kazy, chak-chak, cheburek, doner-lavash, doner-nan, hvorost, irimshik, kattama-nan, kazy-karta, kurt, kuyrdak, kymyz-kymyran, lagman-fried, lagman-w-soup, lagman-wo-soup, manty, naryn, nauryz-kozhe, orama, plov, samsa, shashlyk-chicken(-v), shashlyk-kuskovoi(-v), shashlyk-minced-meat, sheep-head, shelpek, shorpa, soup-plain, sushki, suzbe, taba-nan, talkan-zhent, tushpara-fried/-w-soup/-wo-soup.
- Licence: CC-BY-NC-4.0 on HF ([search summary of HF card](https://huggingface.co/datasets/issai/Central_Asian_Food_Dataset)). The GitHub repo `IS2AI/Central-Asian-Food-Dataset` reports MIT through the GitHub API **[verified]**. The HF and GitHub licences conflict, so treat CAFD as non-commercial unless ISSAI says otherwise.
- There is also a figshare mirror ([figshare](https://figshare.com/articles/dataset/Central_Asian_Food_Dataset/30009277)) and a Kaggle re-upload, `csdepartmentfood/central-asian-food-dataset` (1,009 MB, licence "Unknown") **[verified, Kaggle API]**.

**CAFSD: Central Asian Food Scenes Dataset (Karabay, Varol, Chan; Scientific Reports 2025, DOI 10.1038/s41598-025-95770-9)**
- 21,306 images, 239 classes, 69,856 instances, 18 coarse classes. Splits are train 17,046 / val 2,084 / test 2,176. Sources are 15,939 web-scraped images, 2,324 everyday-life photos and 3,043 video frames. Total size 3.18 GB. Not gated. — [HF issai/Central_Asian_Food_Scenes_Dataset](https://huggingface.co/datasets/issai/Central_Asian_Food_Scenes_Dataset) **[verified]**
- Licence: **CC-BY-4.0 on HF** ([HF](https://huggingface.co/datasets/issai/Central_Asian_Food_Scenes_Dataset)) and **MIT on GitHub** (LICENSE: "MIT License, Copyright (c) 2024 ISSAI") ([GitHub](https://github.com/IS2AI/Central_Asian_Food_Scenes_Dataset)) **[verified]**. Both allow commercial use with attribution. Caveat: about 75% of the images are web-scraped, and their underlying copyright belongs to third parties.
- Direct ZIP: `https://issai.nu.edu.kz/wp-content/themes/issai-new/data/models/CAFSD/CAFSD.zip`. YOLOv8 n/s/m/l/x weights are also available. Labels are in YOLO format (`data.yaml`, nc: 239) — [GitHub](https://github.com/IS2AI/Central_Asian_Food_Scenes_Dataset) **[verified]**
- The HF dataset viewer shows only 4 label classes, which does not match the 239 classes in the description. Use the ZIP or `data.yaml`. — [HF](https://huggingface.co/datasets/issai/Central_Asian_Food_Scenes_Dataset)
- **Full overlap with our ids** (taken from `data.yaml` **[verified]**):
  - Exact CAFD-style ids: achichuk, airan-katyk, asip, bauyrsak, beshbarmak, chak-chak, cheburek, doner-lavash, doner-nan, hvorost, irimshik, kattama-nan, kazy-karta (plus a separate `karta`), kurt, kuyrdak, kymyz-kymyran, lagman-fried, lagman-w-soup, manty, naryn, nauryz-kozhe, orama, plov, samsa, sheep-head, shelpek, shorpa (plus `shorpa chicken`), soup-plain, sushki, suzbe, taba-nan, talkan-zhent, tushpara-fried/-w-soup/-wo-soup.
  - Shashlyk: `beef shashlyk`, `beef shashlyk-v`, `chicken shashlyk`, `chicken shashlyk-v`, `minced meat shashlyk` map to shashlyk-kuskovoi / -chicken / -minced-meat. The "-v" suffix appears to mean on-skewer vs off-skewer, inferred from CAFD naming.
  - Our "extra" classes: `borsch` = borsh, `olivie` = olivye, `pizza`, `hamburger` = burger, `hot dog`, `cutlet` = kotlet, `mashed potato` = kartoshka-pyure, `french fries` = kartoshka-fri, `buckwheat` = grechka, `pasta` = makaron, `crepe` / `crepe w filling` / `pancakes` = blinchik, `cakes` = tort, `tea` = choy, `fried fish` = qovurma-baliq, `fried chicken` / `boiled chicken` / `wings` = tovuq, `pie` / `pastry` ~ perashki, `salad fresh` / `salad with sauce` / `tomato-cucumber-salad` ~ salat, and fruit classes (apple, grapes, melon, watermelon, pomegranate, apricot, etc.) plus `fruits` = meva.
  - Also present, and useful as hard negatives: `vareniki`, `hinkali`, `hachapuri`, `syrniki`, `okroshka`, `baklava`, `lavash`, `bread`, `noodles soup`, `meat based soup`, `rice`, `porridge`, `casserole with meat and vegetables`, `cooked food meat with vegetables` (~ dimlama/qovurma?), `ribs`, `sushi`.
  - **Not in CAFSD:** lagman-wo-soup (CAFD has it), dimlama, mastava, moshxorda, moshkichiri, qozon-kabob, tandir-kabob, dolma, tuxum-barak, shivit-oshi, sumalak, halim, gulyash, ganfan.

**FPB: Food Portion Benchmark (ISSAI, Sanatbyek et al. 2025)**
- 14,083 images, **138 classes of "local Central Asian cuisine"**, captured in a controlled lab with RealSense D455 and smartphones, top-down plus four side views. YOLO boxes include a weight column. Train 9,521 / val 2,365 / test 2,197 with hidden test labels. **Licence CC-BY-NC-4.0.** — [HF issai/Food_Portion_Benchmark](https://huggingface.co/datasets/issai/Food_Portion_Benchmark) **[verified]**; code: [GitHub IS2AI/Multitask-Food-Portion-Estimation](https://github.com/IS2AI/Multitask-Food-Portion-Estimation)
- Its 138 class names were not found in a top-level `data.yaml`. They are probably inside `FPB_Dataset/`. Not checked.

**Small Uzbek Kaggle sets** **[verified, Kaggle API]**
- `sarmuh/uzbek-foods-7-classes` (480 MB, licence CC0 in the search listing): 7,048 images. Classes are Lagmon 1,116, Manti 711, Palov 996, Perashka 1,031, Shashlik 1,691, Shorva 520, Somsa 983. Images come from web scraping and "openly published datasets", with no per-image source links. — [Kaggle](https://www.kaggle.com/datasets/sarmuh/uzbek-foods-7-classes)
- `asrorxolmatov/uzbek-food-classification-osh-kabob-manti` (CC BY 4.0, 43 MB): 390 images, 3 classes (osh, kabob, manti). — [Kaggle](https://www.kaggle.com/datasets/asrorxolmatov/uzbek-food-classification-osh-kabob-manti)

### Inferences
- **CAFSD: usefulness 5/5.** You can crop its boxes into class folders and map them to our ids. This gives real "scene" images (multiple dishes, everyday photos, video frames), which are closer to user photos than CAFD's single-dish images. CAFSD probably includes CAFD images, because it is by the same authors and many classes overlap. **Dedupe against CAFD by perceptual hash before splitting, or the hold-out will leak.**
- **FPB: 3/5.** It is lab-captured with a narrow domain and is NC, but it may add Uzbek-specific classes. Inspect its class list.
- **sarmuh 7-class: 3/5.** It is cheap extra data for plov, samsa, manty, lagman, shashlyk, shorpa and perashki. The images likely overlap with CAFD and the web, so dedupe. Label granularity is coarse: no lagman or shashlyk sub-types. **asrorxolmatov: 1/5**, because it is tiny.

### Gaps
- There is still no academic dataset for the Uzbek-specific dishes: dimlama, mastava, moshxorda, moshkichiri, qozon-kabob, tandir-kabob, tuxum-barak, shivit-oshi, sumalak, halim (Uzbek), ganfan. FPB's class list may contain some of them. Not checked.
- I could not resolve the conflict between CAFD's CC-BY-NC (HF) and MIT (GitHub) licences.

## Q2. Large general benchmarks (Food-101 family, ISIA-500, Food2K, UEC, Vireo, Recipe1M, Nutrition5k, FoodSeg103, Food-11/5K, FoodX-251, MAFood-121, ChineseFoodNet)

### Takeaway
Only Western fast-food and dessert classes overlap reliably: pizza, burger, hot dog, fries, cake. A few other overlaps exist: samosa in Food-101 and ISIA-500; borscht, goulash, Olivier salad, kebab and syrniki in ISIA-500. The rest of our menu is absent. The best extra sources are Food-101 (easy, on HF) and ISIA Food-500 (borscht, goulash, olivier, kebab). Most of these datasets are research-only or have unclear licences.

### Cited Findings
**Food-101 (Bossard et al., ECCV 2014, ETH Zurich)**
- 101 classes, 101,000 images (train 75,750 / val 25,250). HF `ethz/food101`, not gated, licence tag "unknown". — [HF](https://huggingface.co/datasets/ethz/food101) **[verified]**
- Overlapping classes **[verified class list]**:
  - `french_fries` = kartoshka-fri; `hamburger` = burger; `hot_dog` = hot-dog; `pizza` = pizza.
  - `chocolate_cake`, `carrot_cake`, `red_velvet_cake`, `cheesecake`, `strawberry_shortcake`, `cup_cakes`, `tiramisu` = tort.
  - `samosa` ~ samsa. This is visually different: a fried triangular Indian samosa vs a baked tandir samsa. Use it only as a hard negative, or with care.
  - `dumplings` and `gyoza` ~ Chinese jiaozi and potstickers, not manty. Possible negatives for chuchvara/tushpara.
  - `pancakes` ~ blinchik (thick American pancakes, a weak match). `fish_and_chips` / `grilled_salmon` ~ qovurma-baliq (weak). `chicken_wings` ~ tovuq. `steak` / `pork_chop` ~ cutlet? No. `spaghetti_bolognese` / `spaghetti_carbonara` / `macaroni_and_cheese` ~ makaron. `greek_salad` / `caesar_salad` / `beet_salad` ~ salat. `baklava`, `falafel` and `hummus` are not in our set.
- Kaggle mirrors **[verified]**: `dansbecker/food-101` (10 GB), `kmader/food41` (5.7 GB, "Data files © Original Authors"), `hari31416/food-101`. — [Kaggle](https://www.kaggle.com/datasets/dansbecker/food-101)
- Image notes **[prior knowledge, not re-verified]**: images come from foodspotting.com and are max 512 px. The training split was deliberately left with some label noise.
- **UPMC Food-101** (Wang et al. 2015): the same 101 classes with Google-search images plus web text. Mirrors are HF `kkim0451/UPMC-Food101` and Kaggle `gianmarco96/upmcfood101` (8.3 GB, licence "Unknown") **[verified]**. Images are noisier web results.
- **Food-11 caveat:** HF `cv-talks/food-11` is *not* the original EPFL Food-11. It is an 11-dish Food-101 subset (pizza, hamburger, french_fries, lasagna...; train 8,250 / test 2,750) **[verified]** ([HF](https://huggingface.co/datasets/cv-talks/food-11)). The original EPFL Food-11 / Food-5K (Singla et al. 2016) is on Kaggle as `vermaavi/food11` and `trolukovich/food11-image-dataset` (CC0 label in the listing), and `binhminhs10/food5k` / `trolukovich/food5k-image-dataset` **[verified listings]**. Food-11 uses 11 coarse categories (bread, dairy, dessert, egg, fried food, meat, noodles/pasta, rice, seafood, soup, vegetable/fruit), and Food-5K is food vs non-food **[prior knowledge]**.

**ISIA Food-500 (Min et al., ACM MM 2020, ICT-CAS)**
- 500 classes taken from Wikipedia's food lists, 399,726 images, about 40.6 GB. — [PapersWithCode](https://astro.paperswithcode.com/dataset/isia-food-500), [HyperAI mirror](https://hyper.ai/en/datasets/32283)
- Official homepage `http://123.57.42.89/FoodComputing-Dataset/ISIA-Food500.html`, ZIP `http://123.57.42.89/Dataset_ict/ISIA_Food500_Dir/dataset/ISIA_Food500.zip`. It is hosted on a bare IP and may be unreliable; I did not test the link. — URLs from the [unofficial HF loader](https://huggingface.co/datasets/yw26342/test/blob/main/test.py)
- Overlapping classes, from a grep of the 500-name list in that loader **[verified]**:
  - Close matches: `Borscht` = borsh, `Goulash` = gulyash, `Olivier_salad` = olivye, `kebab` ~ shashlyk, `Samosa` ~ samsa (negative).
  - Fast food: `hamburgers` = burger, `Michigan_hot_dog` ~ hot-dog, `Pizza_carbonara` / `Pizza_pugliese` / `Seafood_pizza` = pizza.
  - Cakes: `Cheesecake`, `Strawberry_cake`, `Carrot_cake`, `Butter_cake` ... = tort.
  - Soups and noodles: `Chicken_soup`, `Noodle_soup`, `Beef_noodle_soup`, `Cabbage_soup` ~ soup-plain / shorpa / lagman (negatives). `Fried_noodles` ~ lagman-fried (weak).
  - Fish: `Fish_steak` / `Fish_soup` ~ fish.
  - Negatives: `Syrniki`, `Apple_dumpling`, `Taro_dumpling`.
  - No pilaf/plov, manti, pelmeni, blini, pirozhki, chebureki or khachapuri matched the grep.
- Licence: no official licence was found. The ICT-CAS food datasets are generally distributed for research **[unclear]**.
- **Food2K / "Large Scale Visual Food Recognition" (Min et al., TPAMI 2023)**: 2,000 classes, about 1M images, predominantly Chinese dishes, obtained via an application form **[prior knowledge, not re-verified]**. No HF or Kaggle mirror was found **[verified: HF search "food2k" returned nothing; Kaggle returned nothing]**. Food-500 by Min et al. is the same as ISIA Food-500.

**UEC Food-100 / Food-256 (Matsuda & Yanai 2012; Kawano & Yanai 2014)**
- Mostly Japanese dishes, with some international ones (e.g., pizza, hamburger, hot dog, french fries, jiaozi, naan, croquette) **[prior knowledge, not re-verified]**. Images include bounding boxes. Licence: **research / non-commercial only** **[prior knowledge]**.
- Mirrors **[verified]**: HF `justinsiow/UECFOOD100` (tagged apache-2.0, which is probably wrong), `kng-research/uecfood256`, `hieupth/uec256`, `htanabe/UECFood256` (gated: manual). Kaggle `rkuo2000/uecfood100` (992 MB), `rkuo2000/uecfood256` (4.2 GB), `patriikwattkin/uec-food-256-split`.
- The official site foodcam.mobi now fails a TLS hostname check: the certificate is for mm.cs.uec.ac.jp **[verified, fetch error]**. The data has moved to mm.cs.uec.ac.jp.

**VireoFood-172 / -251 (Chen & Ngo 2016; CityU HK)**: Chinese dishes with ingredient labels, research-only, via request **[prior knowledge]**. Kaggle has only derived or perturbed copies (`ghalibahmed2022/vireofoodtesting`, `.../gaussiannoise-vireofood`) **[verified listing]**. No overlap beyond generic noodles and dumplings.

**Nutrition5k (Google, CVPR 2021)**: about 5k cafeteria dishes with RGB-D video and nutrition data, CC-BY-4.0 **[prior knowledge]**. Kaggle mirrors include `gillesokhin/nutrition5k-dataset` (23 GB, CC BY 4.0), and HF mirrors include `panikos/nutrition5k_dataset` **[verified listings]**. Labels are ingredients, not dishes, so there is no dish-class overlap.

**FoodSeg103 (Wu et al. 2021)**: 7,118 images (train 4,983 / val 2,135), with 103 *ingredient* segmentation classes. HF `EduardoPacheco/FoodSeg103` (apache-2.0 tag). — [HF](https://huggingface.co/datasets/EduardoPacheco/FoodSeg103) **[verified]**. Kaggle `fontainenathan/foodseg103` **[verified]**. Ingredient labels only.

**FoodX-251 (Kaur et al., FGVC6 2019)**: 251 fine-grained classes and about 158k web images, with noisy training labels **[prior knowledge]**. No mirror was found in the HF or Kaggle searches. Classes are mostly Western dishes, so overlap is likely limited to pizza, burger, hot dog, fries and cakes (class list not checked).

**MAFood-121 (Aguilar et al. 2019, Univ. Barcelona)**: 121 dishes from 11 cuisines, 21,175 images **[prior knowledge]**. Kaggle `theviz/mafood121` (762 MB, licence Unknown) **[verified listing]**.

**ChineseFoodNet (Chen et al. 2017)**: 208 Chinese dish classes, about 185k images **[prior knowledge]**. Kaggle `yihfeng/chinesefoodnet` (19 GB, "Apache 2.0" label, likely a re-uploader assertion) **[verified listing]**. Overlap is limited to dumpling and noodle negatives (and ganfan-like rice-with-topping dishes).

**Recipe1M / Recipe1M+ (MIT CSAIL)**: about 1M recipes with images (13M+ for Recipe1M+), research-only via registration **[prior knowledge]**. The recipe titles would include plov, borscht, pelmeni and so on, but the images are noisy and the site has been intermittently unavailable **[not re-verified]**.

### Inferences
- Usefulness ratings for our project:
  - **Food-101: 3/5.** Clean overlap for pizza, burger, hot dog, fries and cake, and it is one line of code on HF. The image style is restaurant and foodie photos.
  - **ISIA Food-500: 3/5.** It is the only large set with borscht, goulash, olivier and kebab, but hosting on a bare IP is a risk.
  - **UEC-256: 1–2/5.** **UPMC: 2/5.**
  - **Food-11/5K: 1/5.** Useful only as a food/non-food gate (Food-5K).
  - **Food2K, VireoFood, ChineseFoodNet, MAFood-121: 1/5.** Mostly dumpling and noodle hard negatives.
  - **Nutrition5k, FoodSeg103: 1/5.** Wrong label type.
  - **Recipe1M: 2/5.** A noisy source for plov, borscht and blini by title search, if it is accessible.
  - **FoodX-251: 1–2/5.**
- Licence pattern: almost all of these are "research use", unclear, or inherited web copyright. For a commercial product, only CAFSD (CC-BY/MIT) and Nutrition5k (CC-BY) are clearly permissive.

### Gaps
- I did not re-verify the Food2K, VireoFood-251, FoodX-251, UEC-256 and MAFood-121 class lists or licence texts. The tool budget ran out, and the UEC site fails TLS.
- I could not confirm whether the ISIA-500 or Recipe1M download links are still alive in late 2026.

## Q3. Regional (Turkish, Indian, Russian) datasets and other sources (MyFoodRepo/AIcrowd, Open Images, ImageNet-21k)

### Takeaway
Turkish datasets give the closest regional match: `manti`, `yaprak_sarma`/`biber_dolmasi` ~ dolma, `kebap` ~ shashlyk, `pirinc_pilavi` ~ rice/plov (a negative), `baklava`. No real Russian food classification benchmark exists. Indian sets give samosa and haleem only as look-alike negatives.

### Cited Findings
- **TurkishFoods-25 (HF `yunusserhat/TurkishFoods-25`)**: 11,461 images (train 9,168 / eval 1,146 / test 1,147), 25 classes **[verified]**. The classes are asure, baklava, biber_dolmasi, borek, cig_kofte, enginar, et_sote, gozleme, hamsi, hunkar_begendi, icli_kofte, ispanak, izmir_kofte, karniyarik, kebap, kisir, kuru_fasulye, lahmacun, lokum, **manti**, mucver, **pirinc_pilavi**, simit, taze_fasulye, **yaprak_sarma**. Overlaps: manti ~ manty (Turkish manti is tiny and yoghurt-topped, visually different from Uzbek manty), yaprak_sarma / biber_dolmasi = dolma, kebap ~ shashlyk, hamsi ~ qovurma-baliq, izmir_kofte ~ kotlet (weak). The licence field is empty, so **unclear**. — [HF](https://huggingface.co/datasets/yunusserhat/TurkishFoods-25)
- **TurkishFoods-15 / "Türk Sofrası"** (Güngör, Baltacı, Erdem & Erdem, SIU 2017): 15 dishes × 500 images. — [paper PDF](https://aykuterdem.github.io/papers/turksofrasi-siu17.pdf), [Hacettepe record](https://avesis.hacettepe.edu.tr/yayin/6187e248-1c37-4ae6-9b61-beb0186dbd88/turkish-cuisine-a-benchmark-dataset-with-turkish-meals-for-food-recognition). Its class list and licence were not confirmed. There is also Kaggle `dietapp/turkish-food` (1.3 GB, licence Unknown, no description) **[verified listing]**.
- **Russian:** the BORSch benchmark (arXiv 2502.18583) covers 1,147 Russian and 823 Ukrainian dishes, with images taken from Wikimedia Commons. It is designed for evaluating VLMs, not as a training set. — [arXiv](https://arxiv.org/abs/2502.18583), [GitHub alavrouk/BORSch](https://github.com/alavrouk/BORSch). The Kaggle searches "russian food", "pelmeni" and "borscht" found no dish-classification dataset. Kaggle `etugoluk/food116` (5.3 GB, no description) showed up under "russian dishes" but is unexplained **[verified listing]**. There is also a tiny Roboflow project `pelmeni-green` — [Roboflow](https://universe.roboflow.com/tagam-low-res-2of2/pelmeni-green).
- **Indian:** Kaggle `iamsouravbanerjee/indian-food-images-dataset` and `bhavikjikadara/indian-food-image-dataset` (CC BY 4.0, 1.9 GB) came up for the "samosa" search **[verified listing]**. The search for "haleem" found no image dataset **[verified]**. Samosa ≠ samsa visually, so these are hard negatives only.
- **MyFoodRepo / AIcrowd Food Recognition Benchmark 2022**: Kaggle mirrors `sainikhileshreddy/food-recognition-2022` (5.3 GB, "Other") and `dschettler8845/food-recognition-benchmark-2022-aicrowd-dataset` **[verified listings]**. It consists of Swiss user photos with segmentation of about 300+ food classes; `manuelposadazartha/food-prep-v21` describes 323-class crops (CC BY-NC-SA) **[verified listing]**. Overlap: mostly generic items such as bread, tea, coffee, fruits, potatoes, pasta, pizza and salad. The image style is real phone photos, which is valuable for meva, choy, makaron and kartoshka **[class-level overlap prior knowledge]**.
- **Open Images V7**: its boxable food classes include Pizza, Hamburger, Hot dog, French fries, Cake, Tea, Pancake, Fruit and more, with CC-BY-2.0 images **[prior knowledge, not re-verified]**.
- **ImageNet-1k/21k**: ImageNet-1k has hotdog, cheeseburger, pizza, mashed potato, carbonara, meat loaf, trifle and espresso. The WordNet noun synsets include pilaf/pilau, shish kebab/shashlik, borsch/borscht, goulash, blini, pirogi/piroshki and dumpling **[prior knowledge, not re-verified]**. Whether the ImageNet-21k (winter21) release has images for each one was not checked. The licence is non-commercial research.
- Other Kaggle finds: `utkarshsaxenadn/fast-food-classification-dataset` (20k images, CC0; burgers, pizza, hot dog, fries...) **[verified listing, classes per its title/prior knowledge]**, and `nikolasgegenava/popular-street-foods` (MIT, 20 MB).

### Inferences
- **TurkishFoods-25: 3/5.** It is the only labelled dolma source, plus a manti look-alike and kebap.
- **AIcrowd/MyFoodRepo: 3/5.** Real phone photos of generic foods (tea, fruit, pasta, potatoes) that pair well with our "everyday" classes, but it is NC.
- **Open Images: 2/5.** Permissive CC-BY, but you have to crop boxes.
- **ImageNet-21k: 2/5.** It may hold plov, shashlik, borscht and blini images, but access requires the ImageNet terms.
- **BORSch / Russian: 1/5.**
- **Indian: 1/5.**
- For dimlama, mastava, moshxorda, qozon-kabob, tandir-kabob, tuxum-barak, shivit-oshi, sumalak and halim, academic datasets do not help. Telegram and own collection remain the only route.

### Gaps
- Not checked: the classes inside Kaggle `etugoluk/food116` and `dietapp/turkish-food`, the Open Images per-class image counts, and which ImageNet-21k synsets have images.
- I found no Kyrgyz, Tajik or Kazakh-only dataset beyond the ISSAI ones. The searches on HF and Kaggle for "kazakh food" and "uzbek" found only the sets above.
