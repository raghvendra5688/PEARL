# LinkedIn post

**Image to attach:** `images/PEARL_HM_Workflow_v2.png` (the main PEARL workflow figure)

![PEARL workflow](images/PEARL_HM_Workflow_v2.png)

---

Molecular property prediction keeps crowning new chemical language models on baselines nobody re-ran - so the field can't tell efficiency gains or retrieval tricks from a stacked comparison. We built a fair, from-scratch benchmark (and RAFE, a label-free retrieval framework) to find out what's actually real.

PAPER. ACCEPTED. 🎉

**PEARL** is officially in at the *Journal of Cheminformatics* - and the finding we're proudest of is the one that made us doubt our own pipeline.

Here's the setup.

Everyone is bolting a giant chemical language model onto molecular property prediction and calling it a day. Usually benchmarked against a baseline *copied from someone else's table*, trained on someone else's split, with someone else's preprocessing.

We wanted to know what survives when you re-train every baseline yourself, on identical splits, with identical budgets.

So we built a ladder 👇

🔧 **LoRA** on three backbones - ChemBERTa, MolFormer, and 3D Uni-Mol. **76–97% fewer trainable parameters**, zero accuracy tax. Efficiency claim: confirmed ✅

🔍 **RAFE** - a novel retrieval augmentation framework that pull a molecule's nearest neighbours out of 250k ZINC compounds via FAISS, compress that neighbourhood into 60 label-free features. No label leakage, no retraining, ~0.13s per molecule.

📊 **7 datasets × 3 tree models × 5 seeds**, every claim backed by paired bootstrap intervals on identical test molecules. Receipts, not vibes.

Then the humbling part 💀

We added a control almost nobody runs: a plain tree ensemble on 473 hand-crafted descriptors. **No transformer anywhere.**

It was best or tied on **3 of 7 datasets.**

And when we swapped carefully retrieved neighbours for **completely random ZINC molecules** - same performance. Our retrieval was never finding analogues. It was describing a neighbourhood. 🫠

What *did* hold up: 3D Uni-Mol took BACE outright (MCC 0.623). RAFE led BBBP and DILI and beat the fine-tuned embedding alone on 4 of 7. LoRA's efficiency never wobbled.

The ask for the field 📢

**Run the boring baseline. Put it in the table - especially when it wins.**

A result you can't separate from a gradient-boosted tree on RDKit descriptors is a result worth stating plainly.

🔗 Code, dataset curation, every in-house baseline: github.com/raghvendra5688/PEARL

#MachineLearning #DrugDiscovery #Cheminformatics #LoRA #RAG #AI4Science

@Hamad Bin Khalifa University @Sidra Medicine @IIT Ropar
