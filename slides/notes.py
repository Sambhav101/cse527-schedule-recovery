"""Speaker notes for the 8-minute talk (build_talk.py writes them to speaker_notes.md; to_pptx.py and
notes_pages.py put them under each slide). Each entry: (planned seconds, slide title, notes).
Written to be spoken at about 120 words a minute: short sentences, one idea each, numbers as they appear on the slide.
Every number comes from the report (report/cvpr/main.tex) and its sources: figures/*_summary.json,
logs/fid_results.json, logs/q4_table.txt."""

NOTES = [
    (10, "Recovering a hidden noise schedule",
     "[0:00] Hi, I'm Sambhav.\n"
     "My question: if you only have a diffusion model's weights, can you find its hidden settings by probing it?"),
    (40, "Motivation",
     "[0:10] Why care? Three reasons.\n"
     "Usability. Weights often travel without their settings. Stable Diffusion 2's 768 model predicts v, and that "
     "lives in a separate config file. ComfyUI even has a node where you pick this by hand. A probe could set it "
     "for you.\n"
     "Security. If weights leak, is the missing config a real barrier? We'll see it isn't.\n"
     "Understanding. Probing shows which noise level the model links to each time step, and where it barely uses "
     "the time step at all."),
    (35, "The setup",
     "[0:50] Here's the game. I pretend I stole the weights. Nobody told me the schedule, the output type, "
     "the time scaling, or the mixing.\n"
     "My first model is Google's DDPM for CIFAR-10.\n"
     "To test other hidden settings, I trained ten of my own: five on MNIST and five on CIFAR-10. Each one hides "
     "one setting.\n"
     "The true settings sit in a separate file. Only the grader reads it."),
    (35, "The problem",
     "[1:25] Why does a wrong table hurt?\n"
     "Same model, same starting noise. Only the table changes.\n"
     "The true table gives clean images. A cosine table gives gray mush, about a third of the normal contrast.\n"
     "And if you give the model a fixed step, 250, 500 or 750, you get patterns or pure noise.\n"
     "So you need the right table."),
    (50, "How probing works",
     "[2:00] Here's the key idea. I add the noise myself, so I know exactly how much there is.\n"
     "Step one: add a known amount of noise to a clean image.\n"
     "Step two: show that same noisy image to the model at every step, 0 to 999.\n"
     "Step three: at each step, check how good the model's cleaned-up guess is.\n"
     "In this example the guess is best at step 281. So this noise level belongs to step 281.\n"
     "Step four: repeat at 40 noise levels, and fill in the rest of the table."),
    (40, "Google CIFAR-10 model",
     "[2:50] First test: the Google model.\n"
     "Red is what probing found. Black is the true table.\n"
     "The median error is 0.9 steps out of 1000. A vote also finds the output type: noise, 20 out of 20.\n"
     "The weak spot is the noisiest end, at the top right. There the model barely uses the step, so the answer "
     "sticks near 990. That's up to 105 steps off.\n"
     "Below step 830, the worst error is 38."),
    (30, "MNIST: linear vs cosine",
     "[3:30] Can it tell two schedules apart?\n"
     "These two MNIST models differ only in their schedule.\n"
     "Each one is recovered within about 2 steps of its own table, and about 100 steps from the other one.\n"
     "So yes, it can tell them apart."),
    (75, "Harder hidden settings",
     "[4:00] Now three harder cases. The trick is the same every time: try each possibility, and keep whatever "
     "gives the best clean image.\n"
     "v-prediction: I don't know what the network outputs, so I read the output four ways and let the noise "
     "levels vote. v wins, 20 out of 20.\n"
     "Time labels from 0 to 1: the plain test is fooled, 302 steps off, and it gives no warning. So I try four "
     "label scales, 0 to 1 up to 0 to 1000, and keep the smallest one that works as well as the best. 1.3 steps.\n"
     "Flow matching: the plain test is fooled again, 58 steps off. So I add the noise both ways, classic and "
     "flow, and keep the one the model cleans better. 4.9 steps.\n"
     "Without these searches the plain test fails silently. They became the setup search, plus an order check "
     "that warns when a table looks wrong."),
    (45, "Five CIFAR-10 models",
     "[5:15] Now the real test: five CIFAR-10 models I trained, each hiding a different setting. No answer key.\n"
     "On every model the median error is about 1 step out of 1000, and every setting is found.\n"
     "To be honest about the worst column: the big errors are only at the noisiest end.\n"
     "And the v model failed my order check: its table goes backwards three times, all at that same noisy end."),
    (55, "Image quality",
     "[6:00] A close table is nice, but do the images match?\n"
     "Same model, same starting noise. True table, recovered table, wrong table.\n"
     "The recovered images look the same as the true ones. The wrong table ruins them.\n"
     "In numbers, FID, lower is better: true 14.58, recovered 14.79, wrong 227.\n"
     "So the recovered table costs about 0.2 to 0.6 FID. A wrong one costs over 200.\n"
     "One note: the pictures are from the Google model, and the FID numbers are from my trained models."),
    (40, "Which probe images?",
     "[6:55] Do you need the training data to probe? If so, this would be much less useful.\n"
     "I tried six kinds of probe images.\n"
     "CIFAR-100 works. The model's own samples work. Even MNIST digits work.\n"
     "Smooth gradients are worse, and pure noise fails completely.\n"
     "So no training data is needed, but the probes should look like real images."),
    (55, "Takeaways, limits and extensions",
     "[7:35] To wrap up.\n"
     "Probing alone, with no config and no training data, recovered the schedule on all eleven models. "
     "The median error was under 7 steps out of 1000, and about 1 step on CIFAR-10.\n"
     "It also found the output type, the mixing and the label range.\n"
     "And the recovered table makes images almost as good as the true one.\n"
     "Limits: the noisiest end is not recovered, and models that don't take a time step as input can't be probed "
     "this way.\n"
     "Next steps: latent models like Stable Diffusion, and fast few-step samplers.\n"
     "Thank you. Happy to take questions."),
]
assert sum(s for s, _, _ in NOTES) == 510
