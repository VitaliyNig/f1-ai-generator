# First local comparison

The initial baseline used three independently authored track packages and 45 installed vehicle profiles per package. The diagnostic convention fixed medium wings, reference pressure ratio 1, no fuel, unit grip and inactive movable aero. For these 135 cases the original and extracted implementations produced identical velocity and normal-load bytes and lap seconds. The host also checked the interval acceleration bytes. Baseline inputs are withheld. These are regression observations on one Windows machine, not a public reproducibility claim.

A separate run used qualifying energy accounting and a hypothetical pit cap of 20 m/s at stations spaced 5 m apart. All 135 cases reported a feasible energy budget and no sampled cap exceedance. This says nothing about native race behavior or continuous speed between samples.

The first banked analytical reference omitted the curvature contribution to vertical load. It overstated the discrepancy. The revised comparison uses an independently solved finite recurrence and reports the exact physical residual separately. See [model limitations](MODELS.md).
