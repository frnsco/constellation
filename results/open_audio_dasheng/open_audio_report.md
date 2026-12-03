# Pure Audio-Only (`mispeech/dasheng-0.6B`, Zero Language Backbone) → Deaf `Qwen/Qwen3-8B` (Open-Caption `OpenSound/AudioCaps`)

- **Audio Donor (ZERO language backbone):** `mispeech/dasheng-0.6B` (self-supervised audio foundation model)
- **Bridge:** Closed-form Ridge fit in `136.4 ms` on `1200` unique free-text audio captions → evaluated on `100` unseen clips
- **Noun-Forcing Probe:** `Listening to this real-world audio recording, I hear the sound of a`

## Quantitative 100-Way Open-Caption Audio Retrieval

| Arm | 100-Way R@1 | 100-Way R@5 | 100-Way R@10 | Median Rank | Centered Cos | Prose R@1 (Unguided / Guided) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OG_Ridge_AST`** | **23.0%** | **58.0%** | **78.0%** | **4.0** | **+0.4288** | **50.0%** (`MedR 1.5`) / **41.7%** (`MedR 2.0`) |
| `Shuffled_Control` | 0.0% | 2.0% | 12.0% | 35.0 | +0.0371 | — / 8.3% (`MedR 8.0`) |

## Unguided vs. Guided `<think>` Generations on 12 Unseen Audio Clips

### Unseen Clip 1: GT = **`Constant rattling noise and sharp vibrations`** ([Listen WAV](media/audio/open_audio_01.wav)) | **SensoryChord:** `['helicopters', 'rotor', 'milling', 'large']`

<details><summary><code>&lt;think&gt;</code> (Unguided)</summary>

Okay, the user mentioned "helicopter rotating large." I need to visualize this. A helicopter's rotors spinning rapidly, creating a strong wind. The sound would be loud and rhythmic. Maybe the vibrations from the blades. Also, the visual of the rotor blades moving quickly against the sky.

I should focus on concrete details. The sensation of wind pushing against my skin, the low hum of the engine, maybe the smell of fuel. Keep it brief but vivid. Make sure to connect the physical sensations with the imagery.

</details>

- **Unguided (Qwen3-8B, zero audio hint):** The helicopter's massive rotors spin with a thunderous whir, their shadow slicing across the ground as the air shudders with each powerful gust. The scent of metal and fuel mixes with the roar of machinery, vibrating through your chest like a living thing.
<details><summary><code>&lt;think&gt;</code> (Guided)</summary>

Okay, the user is describing a sound they're hearing from a helicopter. The words given are "helicopter rotating rotating large." I need to translate that into what the sound actually is and the scene.

First, "rotating" twice might mean the blades are spinning rapidly. Since it's a large helicopter, maybe it's a heavy rotor sound. The repetition could indicate the blades are moving quickly, creating a low-frequency hum with a whirring noise. 

The scene would involve a big helicopter in motion, possibly taking off or hovering. The sound suggests movement, so maybe it's ascending or maneuvering. The environment might be open, like a field or airport, where such a sound would stand out. 

I should make sure the answer connects the auditory description to the visual elements of the scene concisely.

</details>

- **Guided (Qwen3-8B, audio prompt):** A deep, resonant hum pulses as massive rotor blades spin furiously, their rhythmic whoosh echoing through the air—a colossal helicopter ascends, its engine growl blending with the wind’s resistance as it lifts into the sky.
- *(Shuffled Control `['frying', 'baby', 'gigg', 'man']`: A repetitive, syncopated rhythm of overlapping voices—children and adults chanting "man" and "child" alternately, creating a playful, chaotic echo in a crowded room. The sound suggests a group game or ritual where participants mimic each other’s speech in quick succession.)*

### Unseen Clip 2: GT = **`A rocket flies by followed by a loud explosion and fire crackling as a truck engine runs idle`** ([Listen WAV](media/audio/open_audio_02.wav)) | **SensoryChord:** `['sport', 'explosion', 'car', 'car']`

<details><summary><code>&lt;think&gt;</code> (Unguided)</summary>

Okay, the user mentioned "sport car" and asked what I sense. Since I'm an AI, I don't have physical senses, but I can imagine based on descriptions.

I should focus on sensory details like sound, feel, maybe sight. A sport car might have a roaring engine, smooth handling, sleek design. Need to make it vivid and concrete.

</details>

- **Unguided (Qwen3-8B, zero audio hint):** The engine roars with a deep, throaty growl, and the steering wheel vibrates with precise tension as you grip it, fingertips tingling from the leather's warmth. The air hums with the whine of tires gripping asphalt, sharp and alive.
<details><summary><code>&lt;think&gt;</code> (Guided)</summary>

Okay, the user is describing an audio signal from a pure audio-only model. The words are "sport car speed car". I need to imagine the sounds associated with a sports car speeding.

First, think about engine noises. A sports car would have a high-revving engine, maybe a revving sound as it accelerates. Then there's the wind noise, especially at higher speeds. Maybe tire screeching if it's turning sharply. Also, the sound of the car moving quickly, like a whoosh or a rumble. 

Putting this together: the engine's deep growl and the whine of tires on asphalt. The scene has the car accelerating down a straight road, perhaps around a curve, with wind howling past the driver. Need to make sure it's concrete and vivid without using language models.

</details>

- **Guided (Qwen3-8B, audio prompt):** The engine roars low and guttural, blending with the whine of tires screeching against asphalt as the car leans into a sharp turn, wind howling past the driver’s ears.
- *(Shuffled Control `['lawn', 'petrol', 'crowd', 'car']`: The low growl of a lawnmower blends with the deep rumble of a diesel truck idling nearby, punctuated by the sharper whine of a car’s engine accelerating as it passes—a chaotic yet rhythmic symphony of suburban motion.)*

### Unseen Clip 3: GT = **`Humming and vibrating with a man and children speaking and laughing`** ([Listen WAV](media/audio/open_audio_03.wav)) | **SensoryChord:** `['baby', 'infant', 'gigg', 'baby']`

<details><summary><code>&lt;think&gt;</code> (Unguided)</summary>

Okay, the user is using words like "baby," "infant," and "cute" to describe a child. They might be looking for something related to babies or want to express affection.

I should respond with something that reflects warmth and care. Maybe mention softness or comfort since those are common associations with babies.

Need to keep it simple and direct. Use sensory details like touch or sound to make it vivid.

</details>

- **Unguided (Qwen3-8B, zero audio hint):** The gentle cooing of a baby's voice blends with the soft rustle of their tiny blanket, evoking warmth and quiet wonder.
<details><summary><code>&lt;think&gt;</code> (Guided)</summary>

Okay, the user is describing an audio signal with "baby infant cry baby." I need to visualize this. The sound is a high-pitched, repetitive cry. It's probably a newborn or very young child.

The scene might be a hospital nursery or a home setting. Maybe the baby is upset, needing attention. The sound is urgent and emotional. I should focus on the auditory details and the possible context without overcomplicating.

</details>

- **Guided (Qwen3-8B, audio prompt):** A high-pitched, rapid cry echoes, trembling with urgency—a tiny voice pleading for comfort. In the dim light of a hospital room, a swaddled newborn writhes in restless sleep, their cries slicing through silence like a fragile, desperate melody.
- *(Shuffled Control `['keys', 'bells', 'retro', 'car']`: The jingle of loose keys echoes as a motorcycle revs its engine nearby, then a car horn blares abruptly, startling a bicyclist who rings their bell in response.)*

### Unseen Clip 4: GT = **`A train running on a railroad track followed by a vehicle door closing and a man talking in the distance while a train horn honks and railroad crossing warning signals ring`** ([Listen WAV](media/audio/open_audio_04.wav)) | **SensoryChord:** `['train', 'bells', 'toll', 'train']`

<details><summary><code>&lt;think&gt;</code> (Unguided)</summary>

Okay, the user mentioned "train bell toll train." Let me break this down. They might be referring to a scenario where a train's bell is ringing as it passes through a town or station. The words could be connected in different ways—maybe a train with a bell that's tolling, like an old-fashioned signal.

I need to focus on sensory details. What does a train bell sound like? It's deep and resonant, maybe echoing through the area. The movement of the train would create vibrations, perhaps felt through the ground or nearby structures. Also, the visual aspect: the train approaching, the bell's sound waves, the mechanical parts of the train.

The user wants concrete sentences. So I should describe the sounds, maybe the physical sensations, and any associated imagery. Avoid being too abstract. Make sure each sentence is vivid but concise. Check for clarity and ensure that the answer directly addresses the input without adding unnecessary information.

</details>

- **Unguided (Qwen3-8B, zero audio hint):** A low, metallic *ding* echoes through the air as the train’s bell tolls, its resonance vibrating faintly against my ribs. The rhythmic clatter of wheels on tracks blends with the scent of coal smoke lingering in the breeze.
<details><summary><code>&lt;think&gt;</code> (Guided)</summary>

Okay, the user provided a sequence of words: "train bell toll train." I need to interpret this as an audio signal. Let me break it down.

First, "train bell" suggests a bell associated with a train, maybe a station or approaching train. Then "toll" could mean the bell is ringing repeatedly, like a tolling sound. Finally, "train" again might indicate the train is arriving or departing. 

Putting it together, the scene likely involves a train station where a bell is tolling as a train arrives or departs. The sound would be the rhythmic clanging of the bell, signaling the train's movement. I should describe both the sound and the action concisely.

</details>

- **Guided (Qwen3-8B, audio prompt):** The deep, resonant clang of a train station bell echoes, marking the arrival of a steam-powered train hissing and groaning as it pulls into the platform.
- *(Shuffled Control `['cheers', 'crowd', 'bystand', 'person']`: The chaotic hum of a packed arena fades into a sharp *buzz* as a referee’s whistle cuts through the din, signaling a critical moment—someone in the crowd leans forward, eyes wide, while a player staggers toward the sideline, clutching their knee.)*

### Unseen Clip 5: GT = **`Food is frying, and a woman talks`** ([Listen WAV](media/audio/open_audio_05.wav)) | **SensoryChord:** `['sink', 'fauc', 'tap', 'kitchen']`

<details><summary><code>&lt;think&gt;</code> (Unguided)</summary>

Okay, the user mentioned "sink faucet sink kitchen." I need to figure out what they're sensing. Maybe they're in a kitchen and noticed the sink or faucet. The words are repeated, so perhaps they're emphasizing something about the water flow or the sound.

I should focus on concrete details. The cold metal of the faucet, maybe the sound of running water. Or the visual of the sink's surface. Let me make sure it's specific. They might be describing a sensory experience related to the kitchen area. Need to keep it brief but vivid.

</details>

- **Unguided (Qwen3-8B, zero audio hint):** The cold, smooth metal of the faucet glints under the overhead light, while the faint drip of water echoes softly from the drain.
<details><summary><code>&lt;think&gt;</code> (Guided)</summary>

Okay, the user provided a series of words: sink, faucet, kitchen. They want me to describe an audio scene based on these.

First, I need to imagine the sounds associated with each item. A running tap would have water dripping or flowing. Maybe the sound is a steady drip or a soft hiss. The kitchen setting suggests maybe someone is washing dishes or filling a container. 

I should focus on concrete details. The tap's sound could be a rhythmic drip, and perhaps the clink of dishes in the background. Need to make sure it's all auditory without mentioning any language model components. Keep it simple and vivid.

</details>

- **Guided (Qwen3-8B, audio prompt):** The tap drips steadily into the sink, a rhythmic *plink-plink* echoing against ceramic walls. In the kitchen, faint clinks of dishware mingle with the hum of a refrigerator nearby.
- *(Shuffled Control `['crowd', 'applause', 'microphone', 'crowd']`: The sound is a mix of enthusiastic crowd applause, interspersed with the guttural grunts of a pig and distant human voices. A man is likely handling or interacting with the pig amid the cheering crowd.)*

### Unseen Clip 6: GT = **`A man speaks as birds chirp and dogs bark`** ([Listen WAV](media/audio/open_audio_06.wav)) | **SensoryChord:** `['man', 'lecturer', 'mans', 'man']`

<details><summary><code>&lt;think&gt;</code> (Unguided)</summary>

Okay, the user is repeating "man" multiple times. Maybe they're testing if I can recognize repetition or are trying to see my response. They asked what I sense, so I should focus on their input.

I need to respond in 1-2 concrete sentences. The repetition might indicate frustration or a pattern. I should acknowledge the repetition and offer help. Keep it simple and direct.

</details>

- **Unguided (Qwen3-8B, zero audio hint):** The repeated word "man" feels like a rhythmic echo, almost like a heartbeat. It’s subtle but persistent, as if urging attention without demanding it.
<details><summary><code>&lt;think&gt;</code> (Guided)</summary>

Okay, the user is describing an audio signal with repeated "man" sounds. I need to visualize this as a sound effect.

The repetition suggests something mechanical or rhythmic. Maybe like a heartbeat or a machine?

It could represent a character's voice repeating, creating tension or unease. Or maybe it's a looped sound in a scene.

I should connect the sound to a specific scenario. Perhaps a man trapped in a confined space, his voice echoing. That gives a concrete image and emotion.

</details>

- **Guided (Qwen3-8B, audio prompt):** A low, repetitive hum of a man’s voice echoing in a narrow tunnel, growing fainter as if he’s being dragged deeper into darkness. The sound suggests claustrophobia and impending danger.
- *(Shuffled Control `['analog', 'clocks', 'ambulance', 'car']`: A deep, resonant *rumble* echoes as a retro convertible idles at a red light, its analog engine exhaling a rich, throaty growl through cracked tailpipes. The scene pulses with the mechanical heartbeat of a 1960s muscle car, tires softly kissing asphalt as it waits for the green.)*

### Unseen Clip 7: GT = **`A large truck driving by as an emergency siren wails and truck horn honks`** ([Listen WAV](media/audio/open_audio_07.wav)) | **SensoryChord:** `['vehicle', 'speeding', 'towing', 'car']`

<details><summary><code>&lt;think&gt;</code> (Unguided)</summary>

Okay, the user mentioned "vehicle speeding engine car." I need to focus on sensory details. What do I sense? The sound of the engine revving, maybe the vibration from the tires. Also, the smell of exhaust or burning rubber. Let me make sure it's concrete and vivid.

I should answer in 1-2 sentences. Maybe start with the sound, then add another sense like smell. Keep it simple but descriptive.

</details>

- **Unguided (Qwen3-8B, zero audio hint):** The engine roars with a deep, rhythmic growl, vibrating through the pavement beneath my feet. A sharp tang of burnt oil and tire rubber hangs in the air, thickening as the vehicle accelerates ahead.
<details><summary><code>&lt;think&gt;</code> (Guided)</summary>

Okay, the user is describing an audio signal from a vehicle. The words are "vehicle speeding engine car." I need to imagine the sounds.

A speeding car would have a roaring engine. Maybe revving or high RPMs. Also, wind noise as it moves fast. Tires screeching? Or maybe just the engine's growl. 

The scene could be a highway with the car accelerating. Maybe passing another vehicle. The sound suggests urgency or danger. Need to keep it concrete and vivid.

</details>

- **Guided (Qwen3-8B, audio prompt):** The engine roars at high RPMs, blending with rushing wind and distant tire screeches as the car accelerates sharply on a deserted highway. A red sports car overtakes a slower truck, exhaust pipes hissing in sync with the driver’s aggressive throttle.
- *(Shuffled Control `['shining', 'gasoline', 'car', 'car']`: (still thinking — truncated))*

### Unseen Clip 8: GT = **`A child yelling as a young boy talks during several slaps on a hard surface`** ([Listen WAV](media/audio/open_audio_08.wav)) | **SensoryChord:** `['baby', 'infant', 'crying', 'baby']`

<details><summary><code>&lt;think&gt;</code> (Unguided)</summary>

Okay, the user is repeating "baby baby cry baby." They might be feeling anxious or stressed. I should acknowledge their emotions without overanalyzing. Let me focus on a simple, direct response.

I need to respond in 1-2 concrete sentences. Maybe mention the sound of crying and offer comfort. Keep it warm and supportive.

</details>

- **Unguided (Qwen3-8B, zero audio hint):** The high-pitched wail echoes softly, vibrating through the air like a trembling thread. I sense your worry—reach out, and I’ll hold you close.
<details><summary><code>&lt;think&gt;</code> (Guided)</summary>

Okay, the user is describing an audio signal with repeated "baby" sounds. I need to visualize this as a sound effect.

The repetition suggests a continuous, possibly distressing cry. It's likely from a baby in distress or discomfort.

I should convey both the auditory aspect and the implied scene without using language models. Keep it vivid but concise.

</details>

- **Guided (Qwen3-8B, audio prompt):** A high-pitched, repetitive wail echoes, suggesting a distressed infant crying continuously in a dimly lit room, perhaps alone or in urgent need of care. The sound fills the space with raw vulnerability, hinting at fear or hunger.
- *(Shuffled Control `['brush', 'fingers', 'wood', 'person']`: The sound is a repetitive, rhythmic scraping—like a comb dragging through thick hair—as a person meticulously brushes their wig, the soft *wag* of strands catching against the bristles. A small, determined figure sits in front of a mirror, adjusting the wig’s fit with focused, deliberate strokes.)*

### Unseen Clip 9: GT = **`An engine rumbles loudly, then an air horn honk three times`** ([Listen WAV](media/audio/open_audio_09.wav)) | **SensoryChord:** `['vehicle', 'diesel', 'car', 'car']`

<details><summary><code>&lt;think&gt;</code> (Unguided)</summary>

Okay, the user mentioned "vehicle car car car" and is asking what I sense. They want a concrete answer in 1-2 sentences.

I need to focus on sensory details related to vehicles. Maybe sounds or vibrations? The repetition of "car" suggests they're emphasizing something about cars.

The hum of an engine and the vibration through the seat are good physical sensations. Also, maybe the smell of gasoline or rubber. But keep it brief. Let me check if that's within the limit.

</details>

- **Unguided (Qwen3-8B, zero audio hint):** The low hum of an idling engine vibrates through the steering wheel, while the scent of hot metal and exhaust lingers in the air. A distant screech of tires sharpens the senses, blending with the rhythmic thud of pavement beneath the chassis.
<details><summary><code>&lt;think&gt;</code> (Guided)</summary>

Okay, the user is providing an audio signal with repeated words: "vehicle car car car". I need to interpret this as a sound. The repetition might indicate a mechanical noise or engine hum.

The sounds could be from a vehicle's engine, maybe idling or moving. The repetition of "car" suggests it's looping or echoing. Maybe there's a scene where a car is nearby, like passing by or parked. 

I should describe the sound as a low rumble or engine noise. The scene might involve a car approaching, then stopping, creating echoes. Need to keep it concrete and vivid without using language models.

</details>

- **Guided (Qwen3-8B, audio prompt):** A low, rhythmic rumble pulses steadily, like a distant engine idling. A silver sedan glides past, tires whispering against asphalt, its horn blaring once before fading into the hum of traffic.
- *(Shuffled Control `['crying', 'scrambling', 'cried', 'child']`: A high-pitched, jagged wail echoes through a dimly lit room, punctuated by frantic sniffles and muffled sobs—a toddler clings to a frayed blanket, their small body trembling as a parent kneels nearby, whispering reassurances over the chaos.)*

### Unseen Clip 10: GT = **`A person snoring with another man speaking`** ([Listen WAV](media/audio/open_audio_10.wav)) | **SensoryChord:** `['man', 'male', 'flushed', 'man']`

<details><summary><code>&lt;think&gt;</code> (Unguided)</summary>

Okay, the user wrote "man male masculin man" and is asking what I sense. They might be testing if I can handle repeated words or looking for a response to repetitive input.

I need to stay focused on their question without overthinking. The key is to provide a clear, direct answer that's grounded in reality. Let me make sure my response is concise and addresses their query effectively.

</details>

- **Unguided (Qwen3-8B, zero audio hint):** The repetition of "man" and "male" suggests a focus on gender identity or societal roles. I perceive a potential exploration of masculinity or self-identification within these terms.
<details><summary><code>&lt;think&gt;</code> (Guided)</summary>

Okay, the user is describing an audio signal with repeated "man" sounds. It's a pure audio model without language processing. I need to focus on the sound itself and the scene.

The repetition of "man" could be a voice or a mechanical sound. Maybe it's someone repeating the word, but since there's no language backbone, maybe it's more about the phonetic elements. The sound might have a rhythmic pattern. 

What's happening in the scene? If it's a person saying "man" repeatedly, perhaps they're frustrated or stressed. Alternatively, if it's a machine, like a malfunctioning device, producing that sound. But the user mentioned a male voice, so maybe a person. Need to keep it concrete. 

So, the sound is a low, repetitive hum with occasional sharp clicks. The scene has a man pacing nervously, his voice trembling as he repeats "man," indicating anxiety or frustration.

</details>

- **Guided (Qwen3-8B, audio prompt):** A low, repetitive hum with sharp, staccato clicks echoes through a dimly lit room. A man paces restlessly, his breath shallow, muttering "man" under his breath, fingers twitching against a cold metal surface.
- *(Shuffled Control `['ferry', 'dock', 'engines', 'car']`: The low rumble of a ferry’s engine blends with the metallic clang of cargo being hauled onto the dock, while distant honking and tire screeches signal cars weaving through the bustling waterfront chaos.)*

### Unseen Clip 11: GT = **`Thunder and a gentle rain`** ([Listen WAV](media/audio/open_audio_11.wav)) | **SensoryChord:** `['river', 'waterfall', 'turbulent', 'car']`

<details><summary><code>&lt;think&gt;</code> (Unguided)</summary>

Okay, the user provided the words "river," "waterfall," "boat," and "car." I need to figure out what they're sensing. Let me break it down.

First, "river" suggests flowing water, maybe a sense of movement or sound. Then "waterfall" adds a powerful, roaring element. The word "boat" could relate to being on the water, perhaps feeling the motion or the spray. Lastly, "car" might be confusing here—maybe a typo for "cruiser"? Or is there another connection? Wait, maybe the car is part of the scene, like driving near the river?

Putting it together: the user might be imagining a scene by a waterfall with a boat in the river and a car nearby. They want to know the sensory experience. So, focus on sounds (roaring waterfall), touch (misty air, cool breeze), and maybe sight (glistening water). The car could add a contrast, like the hum of an engine against nature's sounds. Need to make sure the answer is concrete and vivid.

</details>

- **Unguided (Qwen3-8B, zero audio hint):** The roar of the waterfall drowns out the distant hum of a car, while mist clings to your skin and the river’s current tugs at the boat’s hull.
<details><summary><code>&lt;think&gt;</code> (Guided)</summary>

Okay, the user provided a list of words: river, waterfall, lake, boat. I need to imagine an audio scene with these elements.

First, think about each sound. A river has flowing water, maybe a gentle rush. Waterfall would be louder, more powerful, with splashing. Lake might have quieter sounds, like lapping waves or maybe some birds. Boat could mean movement, oars, engine noise?

Combine them into a cohesive scene. Maybe a boat is moving through a river near a waterfall and a lake. The sounds should blend naturally. Describe the layers: distant waterfall, rushing river, calm lake, and the boat's movement. Make sure it's vivid but concise.

</details>

- **Guided (Qwen3-8B, audio prompt):** The thunderous roar of a waterfall drowns out the softer trickle of a nearby river, while a wooden boat’s creaking hull cuts through the stillness of a mirror-like lake, its oar strokes rhythmically slicing the water’s surface.
- *(Shuffled Control `['diesel', 'combustion', 'engine', 'car']`: The repetitive throb of an engine revs steadily, accompanied by the gritty scrape of tires gripping asphalt as the vehicle accelerates sharply around a bend.)*

### Unseen Clip 12: GT = **`A woman talks and a baby whispers`** ([Listen WAV](media/audio/open_audio_12.wav)) | **SensoryChord:** `['infant', 'crying', 'baby', 'child']`

<details><summary><code>&lt;think&gt;</code> (Unguided)</summary>

Okay, the user is repeating "baby baby baby child" multiple times. They might be feeling anxious or overwhelmed. I need to respond with empathy and clarity.

I should acknowledge their feelings without overcomplicating things. Maybe mention a sense of urgency or helplessness. Keep it simple and direct.

</details>

- **Unguided (Qwen3-8B, zero audio hint):** I sense an urgent, trembling energy—a mix of vulnerability and frantic hope, like a small hand reaching through fog. The word "child" feels heavier now, as if something fragile is slipping away.
<details><summary><code>&lt;think&gt;</code> (Guided)</summary>

Okay, the user is describing an audio signal with repeated "baby cry" sounds. I need to translate that into a vivid scene.

The sound is repetitive and high-pitched, so it's likely a baby crying. The repetition suggests urgency or distress. Maybe the baby is in discomfort or needs attention. 

I should focus on the auditory details: the high-pitched wails, maybe varying intensity. The scene could be a nursery or a home where someone is responding to the cries. 

Need to keep it concise, 1-2 sentences. Make sure it's concrete without using language models' interpretations.

</details>

- **Guided (Qwen3-8B, audio prompt):** A high-pitched, frantic wail echoes repeatedly, rising and falling like a broken metronome—someone’s infant is screaming urgently, possibly in pain or hunger, while a parent rushes to soothe them.
- *(Shuffled Control `['keyboard', 'computer', 'typing', 'person']`: The repetitive clicks of a computer mouse and the hum of a keyboard suggest a person typing furiously, while faint background chatter implies another individual nearby. A low buzz from the monitor adds tension to the focused activity.)*
