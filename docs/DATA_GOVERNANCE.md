# Data governance

## Dataset licensing policy

**Review each source and release once for the intended use. Routine review does not require inspecting every image.** Reuse that decision for subsequent runs with the same source, version, terms and use. Revisit it when any of these change or new evidence raises a specific concern.

1. **Identify the release.** Record the creator, publisher, source URL, version or immutable revision, review date and any mirror used. Start with the license the creator or publisher declares for that release. Public access or a registry entry alone does not grant permission.
2. **Check the scope.** Preserve the license text or a pinned copy, applicable terms, contributor notices and attribution requirements. Check whether the declaration covers images and labels. Look for explicit exclusions, separately licensed subsets and conflicting upstream terms. Review code and pretrained weights separately.
3. **Record the decision.** State which uses the terms support, including training, evaluation, private checkpoint retention, publication of aggregate results and redistribution of data or weights. Record required credits, license links and changes made to the data. Include these notices when sharing covered material.
4. **Handle exceptions locally.** If an exception or conflict affects a particular source, subset or use, document it and pause that use while resolving it. Exclude affected files when identifiable. If the scope is unclear, seek clarification from the publisher before proceeding with the affected use. Unaffected work can continue.

## Publication

**Public model releases require explicit approval from Yehuda Rubin for the specific version.** Before publication, review performance, known limitations, reproducibility, licenses and the exact files together with the project owner. Resolve outstanding concerns to his satisfaction and obtain his approval for the release and destination. This applies to GitHub, Hugging Face and every other public channel, including hosted inference, checkpoints, adapters, trained heads and fitted routing policies. Keep them private while review or approval is pending. Passing tests, a favorable license review, an earlier release or approval to publish code and aggregate metrics does not authorize a new model release.

Consult the [release review](WEIGHT_RELEASE.md) for the decisions on completed studies and the evidence still needed for each family. It supersedes the initial source inventory for these uses.

By default, publish project code and aggregate results where permitted. Keep source images, labels and trained checkpoints private until the review covers their release. The project's Apache-2.0 license applies to original code. Each third-party component retains its own terms.

For example, the [Sensors09 report](KAGGLE_RESULTS_VISION4_SENSORS09.md) records the declared CC BY 4.0 license for the Roboflow FLIR dataset, credits the sources and describes preprocessing. The report publishes aggregate metrics. The original frames and trained weights remain private.

## Privacy and quality

Exclude personal information and unnecessary geospatial identifiers, and avoid sensitive locations or individual-level analyses. Published examples should be synthetic or explicitly authorized environmental data. Maintain a record of data quality, units, provenance and limits; never treat another model's label as ground truth without qualification.
