The AirPods question is the right one. I'll pull an independent Fable review and check what already exists, then give a hard verdict on whether XRAC matters on a host at all.

No. The AirPods ideas are a hobbyist wrapper. Your own razor is the right one: on a connected laptop, Mac, or phone, XRAC solves nothing that matters. Fable 5.2 reviewed the same brief independently. We agree.

## 1. Innovative, or a wrapper?

**Product novelty: a small Linux convenience. Not a product, and not yours.**

Apple already does the user-visible part on hardware people actually own:

- Adaptive Audio already blends ANC and Transparency from the room.
- Conversation Awareness already ducks the audio when you speak.
- Accessibility Sound Recognition already flags doorbells, alarms, and sirens.
- Recent hearing-aid builds add name notifications.
- Shortcuts already set Noise Control Mode from location, Focus, or time.

Linux does not get that stack. `superultrainc/pods`, `airpods-helper`, and LinuxPods already expose ANC / Transparency / Adaptive on D-Bus. A script that hears a doorbell and calls `pods set noise transparency` is a real weekend utility for a few thousand Linux AirPods users. It does not need a new network. OpenWakeWord, Porcupine, Silero, or YAMNet on the host will do it at well under 1% CPU, with published false-accept numbers you do not have.

Two product facts make idea 2 worse than it sounds. Keeping the bud mic uplink open all day spends Bluetooth radio and bud battery so the laptop can classify audio Apple-class buds already classify locally. And a host round-trip is fine for a doorbell and useless for anything that has to feel like the ear (own voice, occlusion, a siren you need in under a few tens of milliseconds).

Idea 3 (browser WASM, or a Swift app on `CMHeadphoneMotionManager`) does not test XRAC at all. Head-tracking is an Apple API demo.

**Technical novelty on that host: none, except a small binary.**

A wake word on a Mac is already free. Zero-multiply on a machine with AVX and an idle GPU is cosplay. The 134 KB `.wasm` and the 149 KB RV32IC image are a portable golden model for a paper appendix. They are not a reason to ship voice commands. Three holes, if you put XRAC under this demo anyway:

- Every number you verified is text (`text8`, BPE, shifted-MQAR). There is no keyword accuracy and no false accepts per hour.
- "100% zero-multiply" dies at the audio front end unless PDM to features is also add/shift only (CIC, shift filterbank). A float mel spectrogram on the host makes the RTL story irrelevant.
- Shift-DeltaNet is the wrong tool for "ANC / pause / next". That is a 4-class detector. The P=64 MQAR result is 71.8% against Float-DN4 at 95.5%. Recall is collapsing as memory load rises. The 12.8% PPL edge over BitNet is 6.14M tokens. Toy scale.

Fable's extra cut is the one to take seriously: int8 TFLite is already deterministic across CPUs, and a bit-serial int8 design with one reused multiplier can be a few hundred gates. Your 3.66× area win is against `m1_tile`, and the 2.35× / 3.06× energy win is against `int8_tile`. If those tiles are parallel MAC arrays, a time-shared multiplier is the baseline a silicon reviewer will demand. Run that comparison before calling the area result a moat. BES and Airoha DSPs already have MACs. The multiplier is not what they are short of.

## 2. Where this is actually irreplaceable

Only where there is no host, or where the radio, the latency, or the certification costs more than the math.

| Place | Why the laptop excuse dies | Who could care |
|---|---|---|
| In the bud, hearing-aid, or glasses DSP/ASIC | Bluetooth offload adds ~100–200 ms and keeps a radio on. The loop has to close in the ear, in microwatts to a milliwatt. | Sonova, Demant, GN, Knowles, Infineon, TDK. Not Apple. Apple will not license this. |
| A sensor with no phone attached | The whole point is a coin cell or a harvester, 64–256 KB SRAM, no FPU, and a radio that stays asleep until the event is real. One packet can cost more energy than thousands of inferences. | Industrial vibration, smart labels, door/glass sensors. |
| A multiplier-less FPGA or a tiny ASIC | `0 $mul` changes die area only when the part has no DSP slices and you cannot drop in a Cortex-M with a MAC. Sky130 / TinyTapeout is the proof, if it survives a fair serial-MAC baseline. | Open silicon, then a chip team that is gate-limited. Syntiant-class parts already have a toolchain and customers. 2–3× versus your own int8 tile does not move them. You need about 10×, or a design their net cannot fit. |
| A certified, bit-exact loop | The same integer trace on RTL, RV32IC, and x86 is what IEC 62304-style verification wants. Float will not give you that across an implant and a host. | Implant and hearing-aid firmware teams. Sales cycle is years, and they will demand clinical accuracy you have not measured. |

zkML is a bad fit. Comparisons and shifts are the expensive operations there. "LLM in the earbud" is also a bad fit until the P=64 gap closes. Lead with a detector or a short exact state machine, and publish the MQAR curve with the hole visible.

## 3. What to build

Do not build the AirPods demo as evidence of a breakthrough. It runs the model in the one place the model is pointless, and the first reply you will get is "OpenWakeWord already does this." A weekend script that toggles Transparency is fine as a personal tool. Keep XRAC out of the title.

The demo that is hard to fake with a float runtime:

**Keyword spotting from raw PDM, on a part with no multiplier and no radio, with one state hash.**

- Board: iCE40 LP1K (1,280 LUTs, zero DSP blocks) or the Sky130 tile you already have. Power it from a small cell or a harvester.
- Front end included in the zero-multiply claim. If the mel path needs floats, the demo is invalid.
- Task: Google Speech Commands, 12-class, scored against an int8 DS-CNN at the same false-accept rate on a long negative recording. Report the gap.
- Proof: microwatts on the board, and one state hash identical on RTL, RV32I without the M extension, and the `.wasm`. Unplug the laptop. The board keeps detecting.

That is the sentence float cannot say: this net fits a part that has nowhere to put a MAC, and the trace matches the silicon bit for bit.

What falsifies it:

- More than about 2 points behind that int8 DS-CNN at equal false-accept rate.
- A bit-serial int8 core matches your area. Then `0 $mul` was an accounting choice.
- The microphone and the front end dominate the joules, so the 2–3× network saving disappears on the board.
- Node-normalized energy per inference loses to a Syntiant-class part.

Shift-DeltaNet gets a second demo only after that one works: exact O(1) state held for minutes on that same board, doing a delayed-recall task a stateless detector cannot, with the P=64 miss rate printed on the slide. The AirPods stay in the case.
