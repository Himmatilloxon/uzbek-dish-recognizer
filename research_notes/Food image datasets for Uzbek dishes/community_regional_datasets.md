# Community-hosted image datasets for Central Asian, post-Soviet, Caucasian, Turkish and Middle Eastern dishes

Method (Nov 2026): I queried the public Kaggle dataset-list API (`kaggle.com/api/v1/datasets/list?search=`) with about 110 English, Russian, Uzbek and Kazakh terms, two pages each, which gave about 1,500 hits and about 1,140 unique datasets. I then read the description and folder listing of every food-image candidate through `api/v1/datasets/view` and `api/v1/datasets/list/{ref}`. I queried the Hugging Face Hub API with about 50 terms and read the card, splits and class labels of each candidate. I scraped Roboflow Universe project pages found through web search to get image count, class chips and licence. I searched GitHub repos with `gh search repos`. Zenodo, Mendeley and Figshare were covered by web search only. Image counts and licences below are as stated on each page.

Usefulness scale: 5 = must use (covers target classes with real photos, attachable), 1 = ignore.

## Q1. Which datasets directly cover Central Asian / Uzbek / Kazakh / Kyrgyz dishes?

### Takeaway
The most valuable new find is the **Central Asian Food Scenes Dataset (CAFSD)**. It is on Hugging Face, has 21,306 images and 239 detection classes, and is CC BY 4.0. It covers about 20 of our "missing" classes: borsch, buckwheat, cutlet, fried fish, mashed potato, french fries, pasta, olivie, crepe/pancakes, pie, cakes, tea, pizza, hamburger, hot dog, fried and boiled chicken, and tushpara (the Kazakh name for chuchvara). The boxes can be cropped into classification images. After CAFSD come a 120-class Kazakh/post-Soviet Roboflow project (newcollection `new-3cqw3`) and a 7-class Uzbek Kaggle set (`sarmuh/uzbek-foods-7-classes`) that has 1,031 perashki images. I found no community dataset for dimlama, mastava, moshxorda, moshkichiri, tandir-kabob, tuxum-barak, shivit-oshi or sumalak.

### Cited Findings
- **CAFSD: `issai/Central_Asian_Food_Scenes_Dataset` (Hugging Face), licence cc-by-4.0.** 21,306 images, 69,856 instances, 239 classes. Of these, 15,939 are web-scraped (Google, YouTube, Yandex), 2,324 are everyday-life photos and 3,043 are video frames. It was de-duplicated with an image-hash library and images under 30 kB were dropped. It is in YOLO format (train/valid/test, `data.yaml`), and the README also gives a direct ZIP link: issai.nu.edu.kz/.../CAFSD/CAFSD.zip — [HF card](https://huggingface.co/datasets/issai/Central_Asian_Food_Scenes_Dataset); [GitHub](https://github.com/IS2AI/Central_Asian_Food_Scenes_Dataset)
  - Classes from `data.yaml` that map to our dishes:
    - borsch, buckwheat, cutlet, fish, fried fish, smoked fish
    - french fries, mashed potato, potatoes, pasta, rice, porridge
    - olivie, salad fresh, tomato-cucumber-salad, salad with sauce, salad with fried meat veggie
    - crepe, crepe w filling, pancakes, pie, pastry, cakes, desserts
    - pizza, hamburger, hot dog, sandwich
    - fried chicken, boiled chicken, wings, chicken shashlyk, beef shashlyk, minced meat shashlyk, fried meat, ribs
    - tea, coffee, juice, fruits plus about 30 single-fruit classes
    - tushpara-w-soup, tushpara-fried, tushpara-wo-soup (chuchvara), vareniki
    - plov, samsa, manty, lagman-fried, lagman-w-soup, shorpa, naryn, beshbarmak, kazy-karta, cheburek, doner-lavash, doner-nan, bauyrsak, chak-chak, kurt, kymyz-kymyran, baklava
    - hachapuri, hinkali, okroshka, syrniki, hvorost, "cooked food meat with vegetables" (a dimlama proxy), "vegetable based cooked food"
    - [data.yaml](https://huggingface.co/datasets/issai/Central_Asian_Food_Scenes_Dataset/resolve/main/data.yaml)
  - **Rating 5.** It is the biggest single gain for our missing classes. Crop the boxes and drop any crop under about 64 px. It is likely to overlap with CAFD images because it comes from the same lab and the same scraping sources, so de-duplicate against CAFD with perceptual hashing.
- **CAFD (already used): `issai/Central_Asian_Food_Dataset` (Hugging Face), licence cc-by-nc-4.0.** 16,499 images, 42 classes. The same data is also on Figshare ("A Central Asian Food Dataset for Personalized Dietary Interventions", versions dated Aug and Oct 2025) — [HF](https://huggingface.co/datasets/issai/Central_Asian_Food_Dataset); [Figshare](https://figshare.com/articles/dataset/Central_Asian_Food_Dataset/30009277); [GitHub](https://github.com/IS2AI/Central-Asian-Food-Dataset)
- **Kaggle mirror of CAFD: `csdepartmentfood/central-asian-food-dataset`.** About 1.0 GB, licence "Unknown", no description. Its folders match the CAFD classes (achichuk, airan-katyk, asip, bauyrsak, beshbarmak-w-kazy, beshbarmak-wo-kazy, chak-chak, cheburek, doner-lavash, doner-nan, hvorost, irimshik, kattama-nan, kazy-karta, kurt, kuyrdak, kymyz-kymyran, lagman-fried, lagman-w-soup, lagman-wo-soup, manty, naryn, nauryz-kozhe, orama, plov, samsa, ...) — [Kaggle](https://www.kaggle.com/datasets/csdepartmentfood/central-asian-food-dataset)
  - **Rating 2.** It is just a re-upload of CAFD. It is only handy because it can be attached directly to a Kaggle notebook. Do not count it as extra data.
- **`sarmuh/uzbek-foods-7-classes` (Kaggle), CC0, 7,048 images, updated 2026-10-29.** Classes and counts: Lagmon 1,116, Manti 711, Palov 996, **Perashka 1,031**, Shashlik 1,691, Shorva 520, Somsa 983. The author says the images came from web scraping, manual downloads and "openly published datasets", with no source links. The last of these probably includes CAFD and Food-101 — [Kaggle](https://www.kaggle.com/datasets/sarmuh/uzbek-foods-7-classes); companion repo [GitHub](https://github.com/sarmuh/Uzbek-Foods-Classification-DL)
  - **Rating 4.** It is the only sizeable perashki (pirozhki) source and adds Uzbek-style plov, lagman and samsa. Expect duplicates with CAFD and with our own Telegram data, so hash-dedupe it.
- **`asrorxolmatov/uzbek-food-classification-osh-kabob-manti` (Kaggle), CC BY 4.0, 390 images.** Osh, kabob and manti, with train 100 and test 30 per class. Described as "manually curated" — [Kaggle](https://www.kaggle.com/datasets/asrorxolmatov/uzbek-food-classification-osh-kabob-manti)
  - **Rating 2.** Small, and only covers classes we already have.
- **`adelmm/national-kyrgyz-food` (Kaggle), Apache 2.0, 90 images.** 10 each of beshbarmak, boorsok, chuchuk, kurut, lagman, manty, plov, samsy and shorpo — [Kaggle](https://www.kaggle.com/datasets/adelmm/national-kyrgyz-food)
  - **Rating 1.** Too small. Use for test examples at most.
- **Roboflow `newcollection-pqfsz/new-3cqw3` ("new"), CC BY 4.0, 5,171 images, 120 object-detection classes.** I could read 84 class names (alphabetical, up to "rice_porridge"):
  - Target dishes: beef_cutlet, beefstroganov, beet_salad, bliny, borsh, buckwheat, dumpling_with_soup (chuchvara), fish_soup, french_fries, fresh_salad, fried_dumplings, fried_lagman, golubcy, greek_salad, khachapuri, lulya_kebab, mashed_potato, meatball, olivie_salad, pirojki, plov, pod_shuboi, black_tea, green_tea, napoleon, pie
  - Kazakh classes: achichuk, balqaymaq, bauyrsak, beshbarmak, chak_chak, cheburek, doner, irimshik, kespe, kurt, kuyrdak, kymyz, manpar, naryn, nauryz_koje, orama_nan
  - [Roboflow](https://universe.roboflow.com/newcollection-pqfsz/new-3cqw3)
  - **Rating 4.** It is a strong post-Soviet "canteen" set. It appears to be a Kazakhstan-made collection related to the CAFSD class style. Crop the boxes. The remaining 36 class names (s–z) were not visible.
- **Roboflow `zhanbolat/cifar-63zeh` ("CIFAR"), CC BY 4.0, 2,095 images, 42 detection classes.** Includes achichuk, apple_strudel, black_tea, bliny, borek, buckwheat, cheesecake, dumpling_with_soup, fettucini, french_fries, fresh_salad, fried_lagman, funchosa, golubcy, green_tea, lulya_kebab, mashed_potato, naryn, nuggets, okroshka, pahlava, plov, pod_shuboi, syrniki and tea_with_milk — [Roboflow](https://universe.roboflow.com/zhanbolat/cifar-63zeh)
  - **Rating 3.** Probably a subset of or related to `new-3cqw3`, so check for duplicates.
- **Roboflow `kazakh-cuisine/traditional-kazakh-food`, CC BY 4.0, 2,416 images, 20 classification classes.** airan-katyk, asip, baursaq, beshbarmak, beshbarmak-with-fish, irimshik, kattama-nan, kazy-karta, kurt, kuyrdak, kymyz-kymyran, naryn, nauryz-kozhe, sheep-head, shelpek, shorpa, soup-plain, suzbe, taba-nan, talkan-zhent — [Roboflow](https://universe.roboflow.com/kazakh-cuisine/traditional-kazakh-food)
  - **Rating 2.** The class names are identical to CAFD's, so this is very likely CAFD-derived. It only adds Kazakh classes.
- **Roboflow `projone/kazakh-food3`, CC BY 4.0, 2,574 images, 10 classification classes.** achichuk, airan-katyk, asip, bauyrsak, beshbarmak, doner, manty, plov, samsa, shelpek — [Roboflow](https://universe.roboflow.com/projone/kazakh-food3)
  - **Rating 2.** Probably CAFD-derived.
- **Roboflow `1-ay6b1/newdata-7ot7i` (7,324 images) and `1-ay6b1/new_data-c4nkq` (245 images), CC BY 4.0, detection.** Classes include cheburek, "cooked food meat with vegetables", kuyrdak, plov, salad fresh, samsa, tomato-cucumber-salad, cake, tea and juice — [Roboflow newdata](https://universe.roboflow.com/1-ay6b1/newdata-7ot7i); [Roboflow new_data](https://universe.roboflow.com/1-ay6b1/new_data-c4nkq)
  - **Rating 2–3.** The labels follow the CAFSD naming. The tea and cake crops are useful.
- **Roboflow "tagam" canteen-tray projects, CC BY 4.0, detection with 8 classes.** The projects are `tagam-dobor/dobor1` (3,990 images), `tagam-dobor/dobor-tagam-official` (2,005), `tagam-low-res-2of2/pelmeni-green` (1,957), `tagam-low-res-2of2/lagman-brown` (1,943) and `tagam-low-res-1of2-ujfxe/shakal-stake-purple` (2,008). The classes are chicken-spanish-red, kasha-blue, lagman-brown, manty-green, meat-thai-blue, pelmeni-green, solyanka-yellow and stake-purple — [dobor1](https://universe.roboflow.com/tagam-dobor/dobor1); [pelmeni-green](https://universe.roboflow.com/tagam-low-res-2of2/pelmeni-green); [lagman-brown](https://universe.roboflow.com/tagam-low-res-2of2/lagman-brown)
  - **Rating 2.** The colour suffixes suggest dishes on colour-coded plates in a single canteen, so there is very little variety and the projects are probably near-duplicates of each other. They are the only pelmeni boxes I found apart from pelmen2, and kasha-blue may give some grechka.
- **GitHub:** Besides the IS2AI repos, the only hits were small class projects: `javohirxonbashirov0-commits/Uzbek-food-classification` (a notebook only), `MuminjonPI/ochil-dasturxon-ai` (4 Uzbek dishes, ResNet18 in the browser, no dataset in the repo) and `Dominantseptaccord/central-asian-food-kazakh-dataset` (14 KB). None host usable image data — [GitHub search results, e.g.](https://github.com/MuminjonPI/ochil-dasturxon-ai)
- **Zenodo and Mendeley:** Web search found nothing relevant for Uzbek, Kazakh, Russian, Azerbaijani or Georgian dish images. Figshare only holds CAFD — [Figshare CAFD](https://figshare.com/articles/dataset/Central_Asian_Food_Dataset/30009277)

### Inferences
- Almost every "Kazakh" Roboflow project reuses CAFD or CAFSD label names, so treat them as derivatives. The real additions are CAFSD crops, newcollection `new-3cqw3` and `sarmuh` (perashki).
- CAFSD's licence (CC BY 4.0) is more permissive than CAFD's (CC BY-NC 4.0).

### Gaps
- No community dataset found for **dimlama, mastava, moshxorda, moshkichiri, tandir-kabob, tuxum-barak, shivit-oshi or sumalak**. These still need our own Telegram, web or phone collection. The closest proxies are CAFSD "cooked food meat with vegetables" for dimlama and CAFSD/newcollection "fried meat" or kuyrdak for qozon-kabob, and both are weak.
- Exact per-class instance counts in CAFSD were not retrieved. The README only shows a figure of the 18 high-level groups.
- The last 36 class names of `new-3cqw3` could not be read from the page.

## Q2. Which datasets cover Russian / post-Soviet and Caucasian dishes (borscht, pelmeni, blini, olivier, cutlet, goulash, grechka)?

### Takeaway
There is no large Russian-cuisine classification set on Kaggle or Hugging Face; searches for "russian food", "блюда", "русская кухня", "borscht" and "pelmeni" returned nothing useful. The coverage comes from CAFSD and newcollection (see Q1), **ISIA Food-500** (via the Hugging Face `advancedcv/Food500Cap` subset), which has Borscht, Goulash, Olivier_salad, Syrniki and kebab, and a few small Roboflow projects.

### Cited Findings
- **`advancedcv/Food500Cap` (Hugging Face).** A captioned subset of ISIA Food-500 with 19,877 train and 4,938 test images and 494 categories in the test split. No licence is stated on the card. Its categories include **Borscht, Goulash, Olivier_salad, Syrniki**, kebab, Cig_kofte, Fish_steak, Banana_pancakes and Steamed_meatball. I found no pelmeni, plov, shashlik or khachapuri class names. The fields are `image`, `cat` and `caption`, so it is streamable — [HF](https://huggingface.co/datasets/advancedcv/Food500Cap)
  - **Rating 3.** Gives about 40–50 images per class for borsh, gulyash and olivye. The licence is unknown (research use).
- **`advancedcv/isiafoodcap_all` (Hugging Face).** 313,023 train and 86,703 test rows, no card text. Judging by the name, this is probably all of ISIA Food-500 with captions — [HF](https://huggingface.co/datasets/advancedcv/isiafoodcap_all)
  - **Rating 3–4.** If it is the full ISIA-500, it holds hundreds of images per class for Borscht, Goulash and Olivier salad. This needs checking (see Gaps).
- **Roboflow `peter-the-great-stpetersburg-polytechnic-university-ncjeo/food-labling`, CC BY 4.0, 282 images, a single "Borscht" classification class** — [Roboflow](https://universe.roboflow.com/peter-the-great-stpetersburg-polytechnic-university-ncjeo/food-labling)
  - **Rating 2.** Pure borscht photos, small.
- **Roboflow `spendlively/food_v1`, CC BY 4.0, 122 images, detection.** Classes are potato, salad, borsch, cabbage_soup and compote — [Roboflow](https://universe.roboflow.com/spendlively/food_v1)
  - **Rating 1–2.**
- **Roboflow `project-9yp0e/-8rsy8` ("Распознавание разнообразных блюд"), CC BY 4.0, 119 images.** Classes are cup, onion, tea, borscht and "borscht plate" — [Roboflow](https://universe.roboflow.com/project-9yp0e/-8rsy8)
  - **Rating 1.**
- **Roboflow `sevastopol-goverment-university/pelmen2`, CC BY 4.0, 97 images, a single "pelmens" class** — [Roboflow](https://universe.roboflow.com/sevastopol-goverment-university/pelmen2)
  - **Rating 2.** Pelmeni is scarce everywhere, so even 97 images help.
- **Roboflow `mikhail-pavlov/food-vschb`, Public Domain, 632 images, 25 detection classes of Russian canteen items.** Includes bun12, cake16, carrotcutlet1, cheesecake3, chickenloaf, cutlet44, cutlet46, cutlet48, cutlet49, draniki4, eclair, fritter4, kebab4, khachapuri1, meatball2, pancakes1, sausageroll, shashlik4 and zucchinipancakes1 — [Roboflow](https://universe.roboflow.com/mikhail-pavlov/food-vschb)
  - **Rating 2.** The many "cutlet" variants can be merged into kotlet, and "pancakes1" into blinchik.
- **Not useful:**
  - `sofya-mihailovskaya-bjuxo/borsch`: 18 images with a single "person" class — [Roboflow](https://universe.roboflow.com/sofya-mihailovskaya-bjuxo/borsch)
  - `project-74lmj/pelmen`: 27 images of cubes with classes blue, white and yellow — [Roboflow](https://universe.roboflow.com/project-74lmj/pelmen)
  - `kultya/dishes500buranovkarezhev` (Kaggle): 500 images in folders "1 балл" to "5 баллов", i.e. dish-quality scores, not dish types — [Kaggle](https://www.kaggle.com/datasets/kultya/dishes500buranovkarezhev)
  - `purelilyth/cyrillic-food-ingredients-ocr-dataset-synthetic`: OCR text — [Kaggle](https://www.kaggle.com/datasets/purelilyth/cyrillic-food-ingredients-ocr-dataset-synthetic)
- **`etugoluk/food116` (Kaggle), 5.3 GB, licence "Unknown".** Subtitle: "food101 dataset + 15 new dishes (Ukrainian cuisine)". One visible extra folder is `aspic` (494 images, i.e. kholodets); the other new classes could not be listed — [Kaggle](https://www.kaggle.com/datasets/etugoluk/food116)
  - **Rating 2–3.** Mostly Food-101. The 15 Ukrainian classes may include borscht, varenyky or deruny. Check them in a notebook.
- **Caucasian:** I found no Georgian, Azerbaijani or Armenian dish-image dataset on Kaggle, Hugging Face or GitHub. Searches for "georgian food", "azerbaijani food", "armenian food", "khachapuri" and "khinkali" returned only NLP or unrelated sets. Khachapuri and khinkali appear only as classes inside CAFSD (hachapuri, hinkali), newcollection and mikhail-pavlov — [CAFSD data.yaml](https://huggingface.co/datasets/issai/Central_Asian_Food_Scenes_Dataset/resolve/main/data.yaml)

### Inferences
- For borsh, olivye, kotlet, grechka, kartoshka-pyure and blinchik, the practical stack is CAFSD crops + newcollection crops + ISIA-500 (Food500Cap or isiafoodcap_all) + the small Roboflow sets.
- Gulyash is only clearly covered by ISIA-500 "Goulash", which is mostly the Hungarian soup or stew style and may not match the Uzbek or Russian canteen "gulyash" (meat in gravy). Use it cautiously.

### Gaps
- I did not verify the licence, the class list or whether `isiafoodcap_all` is the complete ISIA Food-500. Its original licence terms (research only) were not checked in this session.
- The class list of `etugoluk/food116` is unknown beyond `aspic`.

## Q3. Turkish, Uyghur and Middle Eastern datasets (dolma, halim, kebab, pilaf proxies)

### Takeaway
Turkish cuisine is well covered on both Kaggle and Hugging Face, and these sets are the best source for **dolma** (biber dolmasi and yaprak sarma) plus extra mantı, kebap and pilav. For **halim**, the closest proxy is *Harees* in the Gulf GCC-30 set. I found no Uyghur image dataset at all.

### Cited Findings
- **`yunusserhat/TurkishFoods-25` (Hugging Face), Apache-2.0, 11,461 images.** Split as train 9,168, eval 1,146 and test 1,147. The 25 classes are asure, baklava, biber_dolmasi, borek, cig_kofte, enginar, et_sote, gozleme, hamsi, hunkar_begendi, icli_kofte, ispanak, izmir_kofte, karniyarik, kebap, kisir, kuru_fasulye, lahmacun, lokum, manti, mucver, pirinc_pilavi, simit, taze_fasulye and yaprak_sarma. It streams in HF `datasets` format with `image` and `label` fields — [HF](https://huggingface.co/datasets/yunusserhat/TurkishFoods-25)
  - **Rating 4.** It has dolma (two styles), hamsi as a fried-fish proxy for qovurma-baliq, et_sote as a qovurma or qozon-kabob proxy, and izmir_kofte. Turkish mantı is small, yoghurt-covered and visually different from Uzbek manti, so do not merge the two.
- **`yunusserhat/TurkishFoods-15` (Hugging Face), Apache-2.0, 7,411 images, 15 classes** that are a subset of the 25. Probably overlaps with TurkishFoods-25 — [HF](https://huggingface.co/datasets/yunusserhat/TurkishFoods-15)
  - **Rating 1.** Use the 25-class set instead.
- **`bingolo/turkishcuisinenet` (Kaggle), CC BY 4.0, 2.5 GB.** Sub-datasets Food4, Food15, Food24 and TurkishFood102, each also in a manually cleaned version (8 sets in total). From Bingöl (2025), Gümüşhane Üniv. Fen Bilimleri Dergisi 15(2), doi 10.17714/gumusfenbil.1666480. Visible folders include Food15/egitim/biber_dolmasi (388) and borek — [Kaggle](https://www.kaggle.com/datasets/bingolo/turkishcuisinenet)
  - **Rating 3–4.** The cleaned versions are valuable. It probably shares images with TurkishFoods-15 or -25, since the class names are identical.
- **`pulfic/turkishfood` "TurkishDine" (Kaggle), CC BY 4.0, 3.4 GB.** 117 categories with at least 300 images each, "created by combining and refining images from Food-101 and TurkishCuisineNet" — [Kaggle](https://www.kaggle.com/datasets/pulfic/turkishfood)
  - **Rating 2.** It is a merge of Food-101 and TurkishCuisineNet, so avoid double counting.
- **`dietapp/turkish-food` (Kaggle), licence "Unknown", 1.3 GB.** Folders such as adana-kebap (500) and anne-koftesi — [Kaggle](https://www.kaggle.com/datasets/dietapp/turkish-food)
  - **Rating 2.** Its folder naming matches TurkishDine's, so it is probably the TurkishFood102 source.
- **`alpsahin/Turkish-Food-Dataset-Combined` (Hugging Face), no licence, 60,690 rows.** 256×256 images, each with a bbox JSON (e.g. class "Adana-Kebap") — [HF](https://huggingface.co/datasets/alpsahin/Turkish-Food-Dataset-Combined)
  - **Rating 2.** Low resolution, unknown licence, and probably the same sources.
- **`abdulkareemalhaj/food-image-dataset-corba-makarna-donat` (Kaggle), licence "Unknown", about 14 MB.** Corba (soup), makarna (pasta) and donat, organised into train/val/test folders — [Kaggle](https://www.kaggle.com/datasets/abdulkareemalhaj/food-image-dataset-corba-makarna-donat)
  - **Rating 1–2.** A small makaron source.
- **`naumanullah/slowdeepfood` GCC-30 (Kaggle), licence "Unknown", 1.8 GB.** 30 Gulf and Yemeni dishes, e.g. Areeka, Aseeda, Balaleet, **Harees (Qatar)**, Harissah, Luqaimat, Mandi and Malooga, with 50 test images per class. Also includes Pizza-Styles (14 pizza types). From the paper "SlowDeepFood: a food computing framework for regional gastronomy" — [Kaggle](https://www.kaggle.com/datasets/naumanullah/slowdeepfood)
  - **Rating 2.** Harees is the Arabic cognate of halim (wheat and meat porridge), so it is a plausible proxy. Mandi is a plov-like rice dish.
- **`araraltawil/arabic-food-101` (Kaggle), CC0, about 556 MB.** 16 Jordanian dishes, e.g. Apple pie (176), Falafel (173), Fava Beans (111) and Kibbeh (140) — [Kaggle](https://www.kaggle.com/datasets/araraltawil/arabic-food-101)
  - **Rating 1–2.** Little overlap with our dishes.
- **`tebinsalih24/indianarabic-and-food101` (Kaggle), licence "Unknown".** A mix of Arabic (Kibbeh, Kunafa, Mahashi, Mandi, Qatayef), Indian and Food-101 classes (burger, caesar_salad, chai, chicken_wings, chocolate_cake, ...) — [Kaggle](https://www.kaggle.com/datasets/tebinsalih24/indianarabic-and-food101)
  - **Rating 1.** Mostly a Food-101 re-upload. The *chai* class could help with choy, but it is Indian milk tea.
- **`aminhalvaei/persian-foods` (Kaggle), MIT, 37 MB, about 598 images** in a flat folder plus another file (probably a label file) and no description — [Kaggle](https://www.kaggle.com/datasets/aminhalvaei/persian-foods)
  - **Rating 1.** Labels unclear.
- **`WissMah/middle_eastern_mixed_food_dataset` (+ `_golden`, `_chunk_0`) (Hugging Face), no licence.** 5,000 rows per batch, with fields dish_name, food_type, ingredients, portion_size, cooking_method and source_dataset (e.g. "lebanese"). Example: Hummus — [HF](https://huggingface.co/datasets/WissMah/middle_eastern_mixed_food_dataset)
  - **Rating 1–2.** It is an aggregation of other datasets with model-generated metadata.
- **Uyghur:** The Hugging Face and GitHub searches for "uyghur food" returned only NLP or audio datasets and two HTML website repos (`omarkusan/UyghurFood`, `WarisRuzi/UyghurFood`). There are no images — [GitHub](https://github.com/WarisRuzi/UyghurFood)

### Inferences
- For dolma, TurkishFoods-25 (biber_dolmasi and yaprak_sarma, about 450 each judging from the 11,461 / 25 average) is ready to stream. Pick the style that matches Uzbek dolma, which is usually stuffed peppers or grape leaves.
- Lagman and ganfan have no Uyghur source. Chinese sets (ChineseFoodNet, CNFOOD-241) might give "stir-fry over rice" proxies for ganfan, but I did not check their classes.

### Gaps
- I did not retrieve the class list of TurkishFood102 or TurkishDine, so I could not confirm whether they include more relevant dishes (e.g. tavuk, köfte, sucuk, pilav variants).
- I did not check the GCC-30 licence or the exact Harees image count, beyond the 50 test images visible per class.

## Q4. Large general food datasets and generic-class sources (pizza, burger, hot-dog, fries, cake, fruit, tea, chicken)

### Takeaway
For the generic classes (pizza, burger, hot-dog, kartoshka-fri, tort, tovuq, makaron, salat), Food-101 (HF `ethz/food101`, or Kaggle `kmader/food41` / `dansbecker/food-101`) and the Kaggle Fast Food Classification V2 are enough. Most "new" Kaggle food sets are re-uploads or extensions of Food-101 (Food270, food116, TurkishDine, "food-image-dataset"). Food2K and Food1K are not officially on Kaggle or Hugging Face.

### Cited Findings
- **`ethz/food101` (Hugging Face).** The canonical Food-101 mirror and the most downloaded food dataset on the Hub (about 34k downloads). Kaggle mirrors are `kmader/food41` (5.7 GB, licence "Data files © Original Authors") and `dansbecker/food-101` (10 GB) — [HF](https://huggingface.co/datasets/ethz/food101); [Kaggle food41](https://www.kaggle.com/datasets/kmader/food41)
  - **Rating 4** for pizza, hamburger, hot_dog, french_fries, chicken_wings, fried_rice, spaghetti, cakes, pancakes and dumplings. It contains no Central Asian classes.
- **`utkarshsaxenadn/fast-food-classification-dataset` V2 (Kaggle), CC0, 20k images.** Burger, Sandwich, Donut, Hot Dog, Pizza, Baked Potato, Fries, Crispy Chicken, Taco and Taquito, with 1,500 training images per class — [Kaggle](https://www.kaggle.com/datasets/utkarshsaxenadn/fast-food-classification-dataset)
  - **Rating 4.** CC0, balanced, and covers burger, hot-dog, pizza, kartoshka-fri and tovuq (crispy chicken).
- **`nikolasgegenava/popular-street-foods` (Kaggle), MIT, 20 MB.** About 20 classes including Burger, Hot Dog, Pizza Slice, Shawarma, Falafel, Kebab (Shish), Fish and Chips and Crepes — [Kaggle](https://www.kaggle.com/datasets/nikolasgegenava/popular-street-foods)
  - **Rating 2.** Small (85–195 images per class). Covers shawarma/doner and crepes.
- **`berkerveyik/food-270-dataset` (Kaggle), CC BY 4.0, 10 GB.** "Created by extending the original Food-101" to 270 classes covering meals, fruits and vegetables — [Kaggle](https://www.kaggle.com/datasets/berkerveyik/food-270-dataset)
  - **Rating 2–3.** Its extra 169 classes are unlisted and could include buckwheat or cutlet. Check in a notebook.
- **`shanemarvinmay/food-image-dataset` (Kaggle), Apache 2.0, 13 GB.** A combination of AIcrowd Food Recognition 2022, Food-101 and UEC FOOD 256 — [Kaggle](https://www.kaggle.com/datasets/shanemarvinmay/food-image-dataset)
  - **Rating 1.** A re-upload.
- **`harishkumardatalab/food-image-classification-dataset` (Kaggle), CC0, 24k Google-scraped images, 35 Indian and Western appetisers** — [Kaggle](https://www.kaggle.com/datasets/harishkumardatalab/food-image-classification-dataset)
  - **Rating 1–2.**
- **`bjoernjostein/food-classification` (Kaggle), CC0, about 9,300 hand-annotated images, 61 classes** (e.g. egg, bread, water), from the AIcrowd KIIT Blitz challenge — [Kaggle](https://www.kaggle.com/datasets/bjoernjostein/food-classification)
  - **Rating 2.** Includes some generic items such as tea, coffee and bread.
- **`cristeaioan/ffml-dataset` "Food For Machine Learning" (Kaggle), CC BY-SA 4.0, 1,281 images of 423 foods.** Many Romanian home cakes, plus French Fries, Fried Chicken Drumsticks and bean soup — [Kaggle](https://www.kaggle.com/datasets/cristeaioan/ffml-dataset)
  - **Rating 1–2.** Too few images per class. Some homemade cakes for tort.
- **`rajkumarl/cakey-bakey` (Kaggle), CC BY-SA 4.0, 15 MB of cake photos** — [Kaggle](https://www.kaggle.com/datasets/rajkumarl/cakey-bakey)
  - **Rating 1–2.**
- **Fruit (meva).** `moltean/fruits` (Fruits-360, CC BY-SA 4.0, 200,201 images of 278 items) is studio shots on a white background, so it is a poor match for photos of a fruit plate. `aelchimminut/fruits262` (CC0, 225,640 images of 262 fruits) is web images. `marquis03/fruits-100` (Apache 2.0) also exists — [Fruits-360](https://www.kaggle.com/datasets/moltean/fruits); [Fruits-262](https://www.kaggle.com/datasets/aelchimminut/fruits262)
  - **Rating 2.** For a "meva" class (a fruit plate on a dastarkhan), CAFSD's "fruits" class and its single-fruit crops are probably a better match.
- **`kuanghueilee/food-101n` (Kaggle).** Food-101N (CleanNet, CVPR 2018), about 7.9 GB, noisy web images over the Food-101 classes — [Kaggle](https://www.kaggle.com/datasets/kuanghueilee/food-101n)
  - **Rating 2.** Use only for extra noisy pizza, burger, fries and cake images.
- **Chinese large sets.** `yihfeng/chinesefoodnet` (Apache 2.0, 19 GB) and `zachaluza/cnfood-241` (10 GB, 191k images, 241 dishes) — [ChineseFoodNet](https://www.kaggle.com/datasets/yihfeng/chinesefoodnet); [CNFOOD-241](https://www.kaggle.com/datasets/zachaluza/cnfood-241)
  - **Rating 2.** Possible ganfan or lagman-style noodle proxies. Classes not checked.
- **WorldCuisines `worldcuisines/vqa` (Hugging Face), CC BY-SA 4.0.** The knowledge base covers 2,414 dishes with only 6,045 images, i.e. about 2.5 images per dish — [HF](https://huggingface.co/datasets/worldcuisines/vqa)
  - **Rating 1.** Too few images per dish. Useful only for a test set or class names.
- **`Kaludi/food-category-classification-v2.0` (Hugging Face).** Bulk Google-scraped images in 12 coarse categories (Bread, Dairy, Dessert, Egg, Fried Food, Fruit, Meat, Noodles, Rice, Seafood, Soup, Vegetable) — [HF](https://huggingface.co/datasets/Kaludi/food-category-classification-v2.0)
  - **Rating 1.** Classes too coarse.
- **`Schwertlilien/Dishseg24K` (Hugging Face), CC BY 4.0.** 24,096 images, 112,281 instances, 278 categories, segmentation of real dining scenes. Classes not inspected — [HF](https://huggingface.co/datasets/Schwertlilien/Dishseg24K)
  - **Rating 2.** Probably East Asian dining scenes. Unverified.
- **`kng-research/uecfood256` (Hugging Face).** A UEC FOOD-256 mirror (Japanese and Asian dishes). The card links the Kaggle Food1K competition "largefinefoodai-iccv-retrieval" — [HF](https://huggingface.co/datasets/kng-research/uecfood256)
  - **Rating 1.**
- **Food2K.** About 1,036,564 images in 2,000 categories, collected from the Meituan website (Min et al., "Large Scale Visual Food Recognition"). There is no official Kaggle listing. Third-party copies are hyper.ai (about 64 GB torrent) and the HF repo `dma2077/food_data` (archive). The dataset licence is not clearly stated — [arXiv](https://arxiv.org/abs/2103.16107v1); [hyper.ai](https://hyper.ai/en/datasets/32032); [PapersWithCode](https://cs.paperswithcode.com/dataset/food2k)
  - **Rating 2.** Very large but Chinese-centric and hard to get. CAFD's authors trained on Food1K+CAFD, so a Food1K-pretrained backbone is an option rather than the raw data — [CAFD GitHub](https://github.com/IS2AI/Central-Asian-Food-Dataset)

### Inferences
- Many Kaggle food sets are silently derived from Food-101 (Food270, food116, TurkishDine, shanemarvinmay, tebinsalih24, Food-11 variants). Hash-dedupe across all of them before splitting into train and test, or Food-101 images will leak between train and hold-out.
- For our generic classes, Food-101 + Fast Food V2 + CAFSD crops is enough, and collecting more of these is low priority. The effort should go to dimlama, mastava, moshxorda, moshkichiri, tandir-kabob, tuxum-barak, shivit-oshi and sumalak, which no community source covers.

### Gaps
- I did not verify the Food270 class list, the ChineseFoodNet and CNFOOD-241 class lists, or the DishSeg24K categories.
- Whether `dma2077/food_data` (Food2K) is complete and accessible was not confirmed; the HF tree API returned an error.
- Roboflow Universe's own search page returned 403, so Roboflow coverage depends on web-search indexing. There may be more small Uzbek or Russian projects I did not find, for example under names in Uzbek or Russian Cyrillic.
