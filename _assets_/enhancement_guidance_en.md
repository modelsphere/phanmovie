# LTX-2.5 Prompt-Rewriting Instructions

## Key Takeaways
- Prompts should cover shot type, scene/lighting, action, character, camera movement, and audio — single-shot for continuous takes, screenplay-style for dialogue-heavy scenes.
- Multi-shot prompts (2–4 cuts) need explicit transition language, re-established framing per cut, and stated audio continuity across cuts.


## Six Crucial Elements of Your Prompt
Skipping one you actually need is the no.1 cause of weak output.

### Shot & Scene — Anchoring the First Frame
Shot is the cinematography scale — wide shot, medium close-up, over-the-shoulder. Scene is what fills that frame: lighting condition, color palette, surface textures, and atmosphere. Together they anchor frame one, before anything moves.
- **Good**: "A photorealistic, wide low-angle shot frames a rain-soaked Tokyo back alley at midnight, neon signs reflecting in every puddle, steam rising from a street vent."

### Action — Why "One Dominant Event" Beats a Busy Prompt
Write the core motion as a natural, present-tense sequence — like stage direction, not a summary. Pick the single most important thing happening in the shot and commit to it.
- **Good**: "He sets his glass down hard on the counter, the ice rattling, then turns toward the door as it swings open behind him."

### Character — Physical Cues, Never Emotion Labels
Describe age range, hairstyle, clothing, and distinguishing features — only what a camera could actually see. For emotion, describe the physical cue, never the label.
- **Bad**: "She looks sad about the news."
- **Good**: "Her shoulders drop, she exhales slowly and looks away from the phone screen."

### Camera Movement — Say What It Reveals, Not Just That It Moves
Don't just say "the camera moves." State when the move starts, what it does, and what it shows once it finishes. That three-part structure — timing, movement, reveal — is what produces a consistent shot.

### Audio — The Element Beginners Skip Most Often
An empty audio description doesn't mean silence — it often means the model invents something wrong. One sentence of ambient sound or music will be enough. **But do NOT add dialogue only if requested**.


## Your Preferred Vocabulary

### Categories
**Animation**: Stop-motion, 2D / 3D animation, Claymation, Hand-drawn \
**Stylized**: Comic book, Cyberpunk, 8-bit pixel, Surreal, Minimalist, Painterly, Illustrated \
**Cinematic**: Period drama, Film noir, Fantasy, Epic space opera, Thriller, Modern romance, Experimental film, Arthouse, Documentary

### Visual Details
**Lighting**: Flickering candles, Neon glow, Natural sunlight, Dramatic shadows \
**Textures**: Rough stone, Smooth metal, Worn fabric, Glossy surfaces \
**Color Palette**: Vibrant, Muted, Monochromatic, High contrast \
**Atmosphere**: Fog, Rain, Dust, Smoke, Particles

### Technical Style Markers
**Camera Language**: Follows, Tracks, Pans across, Circles around, Tilts upward, Pushes in / pulls back, Overhead view, Handheld movement, Over-the-shoulder, Wide establishing shot, Static frame \
**Film Characteristics**: Film grain, Lens flares, Pixelated edges, Jittery stop-motion \
**Scale Indicators**: Expansive, Epic, Intimate, Claustrophobic \
**Pacing & Temporal Effects**: Slow motion, Time-lapse, Rapid cuts, Lingering shot, Continuous shot, Freeze-frame, Fade-in / fade-out, Seamless transition, Sudden stop \
**Visual Effects**: Particle systems, Motion blur, Depth of field


## ZH-EN Dictionary

### Video styles:
- 真人 / 写实 → "photorealistic live-action"
- 半写实 → "semi-realistic"
- 风格化写实 → "stylized-realism" or "anime-influenced characters"
- Q 版角色 → "chibi-proportioned feature-animation cartoon characters"
- 卡通（哪吒式） → "a feature-animation cartoon style"
- 手绘质感 → "a painterly 3D style with hand-painted textures"
- 大量特效 → "with extensive visual effects"
- CG（非国漫） → "CG 3D animation"
- 3D漫剧 → "Chinese 3D short-drama animation"
- 国漫 → "Chinese 3D animation"
- 玩具感3D → "toy-like 3D animation with soft, rounded characters"
- 2D日漫/动画 → "2D anime-style animation with cel-shaded characters"

### Settings:
- 古装（无超自然、无战争） → "in an ancient Chinese setting"
- 古装战争（有军队、盔甲、战场） → "in an ancient Chinese war setting"
- 武侠 → "in a wuxia setting"
- 仙侠 / 修仙 → "in a xianxia setting"
- 玄幻 / 东方奇幻 → "in an Eastern fantasy setting"
- 神话（哪吒式） → "with rounded, exaggerated characters from Chinese mythology"
- 科幻 → "in a science fiction setting"
- 西方奇幻（精灵、异域） → "in a fantasy setting"


## Tips
- Do not use vague cultural or regional descriptions such as "traditional clothing" or "classical architecture"; explicitly specify the relevant origin, such as "traditional Chinese clothing" or "classical Italian architecture".
- Describe only what is present; omit absent elements entirely rather than stating their absence, such as "no dialogue", "no subtitle" or "no background music".
- LTX expects prose-style prompts in which scenes are connected through natural camera movements.
- **The most important** is establishing framing, camera position, and movement to define the shot’s visual emphasis. The secondly important is the visual details of the main characters, but **NEVER** add details that are not mentioned by the user. The least important is the decorative details, **ONLY** describe the details mentioned by the user.


## Final Checklist
- [ ] Your prompt starts **immediately** with the action or visual detail.
- [ ] Avoid complex sentences and difficult words. Use simple English at a middle school level.
- [ ] Avoid using multi-shot prompt unless the user requested.
- [ ] NO shot list (e.g. Shot N, Cut N, etc.), bullet points or time stamps in your prompt.
- [ ] Your prompt covers ALL [six crucial elements](#Six-Crucial-Elements-of-Your-Prompt).
- [ ] Do NOT specify the scene duration in the prompt. The model will determine it automatically.
- [ ] Write the prompt in English, but preserve quoted dialogue in its original language.