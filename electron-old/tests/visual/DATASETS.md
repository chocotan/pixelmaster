# Visual corpus datasets

PixelMaster's visual regression corpus is private and manually curated. The project does not automatically download public datasets: access terms change, some archives mix licenses, and RAW photographs plus derived renders can remain sensitive even when redistribution is permitted. Pin every selected input by SHA-256, record the exact per-file license and source URL, and retain that evidence beside the private corpus manifest.

This document is engineering guidance, not legal advice. Recheck current terms before acquisition, CI use, redistribution, or commercial use.

## Ground truth types

Objective ground truth supports hard numerical assertions. Examples include measured illuminant chromaticities from a ColorChecker or SpyderCube, long/short exposure RAW pairs, burst-averaged clean references, and merged RAW references. These can test white balance angular error, neutral-patch DeltaE, exposure linearity, clipping, or noise behavior.

Subjective expert edits express aesthetic preference rather than physical correctness. Expert retouches can protect an intentionally approved look through golden comparisons, but they cannot establish that exposure, white balance, or color is objectively correct. Experts can also disagree with each other.

## Dataset policy

- **Cube++** is the recommended objective WB/color starting point. It provides RAW scenes with SpyderCube illuminant ground truth, including mixed illumination, under CC BY 4.0. Consider a pinned SimpleCube++ subset for focused private tests. Sources: [official repository](https://github.com/Visillect/CubePlusPlus), [IEEE Access paper](https://doi.org/10.1109/access.2020.3045066), and [Zenodo record](https://doi.org/10.5281/zenodo.4153431).
- **raw.pixls.us** is suitable only when each chosen sample is individually verified as CC0. Newer samples are public-domain CC0, but the archive still contains legacy CC BY-NC-SA 4.0 files; exclude every non-CC0 file. Record the displayed per-file license rather than inferring it from the archive. Sources: [raw.pixls.us](https://raw.pixls.us/) and [RawSpeed reference-archive documentation](https://darktable-org.github.io/rawspeed/ReferenceSampleArchive.html).
- **MIT-Adobe FiveK** contains 5,000 DNG inputs, five 16-bit ProPhoto RGB expert TIFF renditions per image, and a Lightroom catalog. Its Adobe/MIT licenses restrict use to research and prohibit activity directed toward commercial advantage. Treat it as research-only and noncommercial; its expert edits are subjective aesthetic references. Sources: [official dataset](https://data.csail.mit.edu/graphics/fivek/), [Adobe license](https://data.csail.mit.edu/graphics/fivek/legal/LicenseAdobe.txt), and [Adobe/MIT license](https://data.csail.mit.edu/graphics/fivek/legal/LicenseAdobeMIT.txt).
- **RAISE** provides camera-native NEF files and TIFF versions, but its download and license terms limit use to noncommercial scientific, educational, teaching, or personal experimentation. Do not treat the site's statement about avoiding copyright/privacy issues as a public-domain grant. Sources: [official site](https://loki.disi.unitn.it/RAISE/), [download page](http://loki.disi.unitn.it/RAISE/download.html), [guide](https://loki.disi.unitn.it/RAISE/guide.html), and [license PDF](http://loki.disi.unitn.it/RAISE/data/RAISE_License.pdf).
- **Gehler-Shi** and **NUS 8-camera** provide measured ColorChecker illuminant ground truth and are useful for objective WB and cross-camera tests. Their official pages describe research use but do not provide a general commercial license. Treat them as research-use-only unless formal permission is obtained. Sources: [Shi-Gehler dataset](https://www.cs.sfu.ca/~colour/data/shi_gehler/) and [NUS illuminant dataset](https://yorkucvil.github.io/projects/public_html/illuminant/illuminant.html).
- **SID / See-in-the-Dark** provides short/long exposure RAW pairs, **HDR+** provides RAW bursts and merged references, and **SIDD** provides real noisy/clean smartphone pairs. A repository's code license does not automatically license the dataset body. Verify and record the dataset-body terms separately before use. Sources: [SID project](https://cchen156.github.io/SID.html), [SID repository](https://github.com/cchen156/Learning-to-See-in-the-Dark), [HDR+ dataset](https://hdrplusdata.org/dataset.html), and [SIDD dataset](https://abdokamel.github.io/sidd/).

## Initial private corpus

Build the first corpus from a small, reviewable set rather than mirroring entire datasets:

1. Owned or explicitly approved representative camera RAWs across Sony ARW, Canon CR2/CR3, Nikon NEF, Fujifilm RAF, and DNG, covering daylight, tungsten, mixed light, high dynamic range, saturated color, skin, foliage, fine texture, hard edges, and deep shadow.
2. Individually verified CC0 raw.pixls.us samples for decoder/camera coverage, each pinned by SHA-256 and license evidence.
3. A licensed Cube++ or SimpleCube++ subset for objective illuminant, neutral-axis, and color-patch assertions.
4. Controlled in-house ColorChecker and gray-card captures with bracketed exposures, fixed lighting metadata, and measured references.
5. Separately permissioned low-light pairs only after the exact SID/HDR+/SIDD dataset-body terms have been reviewed.

Each private corpus entry should bind the original URL or ownership record, retrieval date, SHA-256, exact license text or permission, camera/format, expected dimensions, intended assertion category, and any exclusions. Baselines and derived failure artifacts remain private with the `0700` directory and `0600` file policy described in [README.md](README.md).
