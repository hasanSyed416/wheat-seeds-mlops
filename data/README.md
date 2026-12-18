# Source data

`train_seeds.csv` is the student-provided CSV with 199 rows and eight columns. All rows exactly match measurements in the original UCI Seeds dataset. It contains 66 Kama, 68 Rosa and 65 Canadian kernels. The original dataset includes 210 rows; this project uses only the 199 supplied rows and does not use the other 11. This is a subset rather than the full UCI source file.

Original source: Charytanowicz, M., Niewczas, J., Kulczycki, P., Kowalski, P., Lukasik, S. (2010). Seeds [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5H30K. CC BY 4.0. See https://archive.ics.uci.edu/dataset/236/seeds for metadata and https://www.kaggle.com/datasets/jmcaro/wheat-seedsuci for the assignment's approved listing.

Source columns: Area, Perimeter, Compactness, Kernel.Length, Kernel.Width, Asymmetry.Coeff, Kernel.Groove, Type. Type 1 = Kama, 2 = Rosa, 3 = Canadian. Internal labels 0, 1, 2. The loader maps source column names to the shared inference schema; no source values are edited.
