"""Build the balanced 450-prompt RL dataset for Anima-Gem-3.8B v1 (data/v38b_rl_prompts_450.json).

Composition (450 unique prompts, zero overlap with eval sets):
  - 160 pure 2D Pixiv / NL prompts from v2_rl_prompts_600.json
  - 110 @artist + canonical character prompts from v2_rl_prompts_600.json
  -  45 short / neutral portraits (anti-2.5D drift like liz02, no '2d anime' crutch)
  -  35 dim / dark-lit interior & night scenes (anti-silhouette crush like liz04)
  - 100 hard Qwen3.5-4B prompts (35 multi-character spatial, 25 4-panel/2-panel anime,
        20 readable quoted text/signs/speech bubbles, 20 dynamic fisheye/reflection/action)
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]


def build_short_portraits() -> List[Dict[str, Any]]:
    """45 short, minimal-tag portraits that trigger 2.5D drift in unaligned 3.8B models."""
    templates = [
        "masterpiece, best quality, score_9, 1girl, solo, face, close-up portrait, looking at viewer, gentle smile, dark brown hair, hazel eyes, soft daylight",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, upper body, black bob hair, silver eyes, closed mouth, calm expression, plain light background",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, wavy chestnut hair, amber eyes, looking at viewer, turtleneck sweater, window light",
        "masterpiece, best quality, score_9, 1girl, solo, headshot, straight raven hair, blunt bangs, red eyes, neutral expression, soft studio shadows",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, platinum blonde hair, blue eyes, slight head tilt, parted lips, warm afternoon glow",
        "masterpiece, best quality, score_9, 1girl, solo, upper body, messy auburn hair, freckles, green eyes, looking at viewer, knit cardigan",
        "masterpiece, best quality, score_9, 1girl, solo, face focus, long silver hair, violet eyes, serene gaze, white collared shirt, pale sky background",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, short dark blue hair, golden eyes, faint blush, looking over shoulder, soft breeze",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, honey blonde ponytail, emerald eyes, bright smile, school blazer, clear morning light",
        "masterpiece, best quality, score_9, 1girl, solo, close-up, ash gray hair, long eyelashes, teal eyes, resting chin on hand, cozy cafe window",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, burgundy hair, side braid, dark eyes, serious expression, black coat, overcast light",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, shoulder-length caramel hair, warm brown eyes, round glasses, gentle smile, bookstore background",
        "masterpiece, best quality, score_9, 1girl, solo, upper body, pale pink hair, twin braids, ruby eyes, looking at viewer, lace collar",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, long black hair, hime cut, indigo eyes, composed expression, sliding shoji door behind",
        "masterpiece, best quality, score_9, 1girl, solo, face, portrait, curly copper hair, bright green eyes, laughing softly, sunlit balcony",
        "masterpiece, best quality, score_9, 1boy, solo, portrait, tousled black hair, sharp gray eyes, looking at viewer, white dress shirt, soft window light",
        "masterpiece, best quality, score_9, 1boy, solo, upper body, silver hair, blue eyes, calm half-smile, dark turtleneck, cool ambient light",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, long lavender hair, golden eyes, closed mouth, looking at viewer, minimal cream background",
        "masterpiece, best quality, score_9, 1girl, solo, close-up portrait, dark green hair, wispy bangs, yellow eyes, curious gaze, striped shirt",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, blonde wolf cut, sapphire eyes, confident smirk, leather jacket, urban afternoon",
        "masterpiece, best quality, score_9, 1girl, solo, upper body, long white hair, crimson eyes, quiet melancholic look, snow falling softly outside",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, chestnut twin buns, brown eyes, cheerful expression, cream hoodie, soft indoor light",
        "masterpiece, best quality, score_9, 1girl, solo, face focus, glossy black hair, dark brown eyes, ear tucked hair, golden hour rim light",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, mint green short hair, amber eyes, subtle smile, oversized white shirt, sunlit room",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, dusty rose hair, wavy bangs, violet eyes, looking at viewer, pearl earrings",
        "masterpiece, best quality, score_9, 1girl, solo, upper body, dark brown high ponytail, bright blue eyes, athletic jersey, stadium sunlight",
        "masterpiece, best quality, score_9, 1girl, solo, close-up, jet black hair, half-closed gray eyes, mole under eye, white scarf, winter light",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, golden blonde long hair, turquoise eyes, peaceful closed-mouth smile, flower crown",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, short copper bob, warm hazel eyes, beret hat, autumn leaves blurred behind",
        "masterpiece, best quality, score_9, 1girl, solo, upper body, navy blue hair, straight bangs, cyan eyes, sailor uniform, classroom window",
        "masterpiece, best quality, score_9, 1boy, solo, close-up portrait, warm brown hair, glasses, gentle expression, cardigan, library daylight",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, silver-blue hair, braided crown, pale blue eyes, serene look, crisp morning light",
        "masterpiece, best quality, score_9, 1girl, solo, face, portrait, espresso brown hair, warm dark eyes, slight blush, soft knit scarf",
        "masterpiece, best quality, score_9, 1girl, solo, upper body, strawberry blonde hair, green eyes, holding coffee cup, morning kitchen light",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, charcoal black hair, asymmetrical bangs, amber eyes, black choker, neutral wall",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, peach blonde hair, fluffy bob, sky blue eyes, smiling at viewer, spring sunlight",
        "masterpiece, best quality, score_9, 1girl, solo, close-up portrait, mahogany hair, swept bangs, emerald eyes, rain droplets on window glass",
        "masterpiece, best quality, score_9, 1girl, solo, upper body, long ivory hair, warm golden eyes, linen dress, dappled garden light",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, deep purple hair, low ponytail, silver eyes, calm gaze, blazer and tie",
        "masterpiece, best quality, score_9, 1girl, solo, face, portrait, dark blonde hair, messy strands, hazel eyes, sunlit studio portrait",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, black braided pigtails, bright brown eyes, glasses, gentle smile, warm afternoon",
        "masterpiece, best quality, score_9, 1girl, solo, upper body, ginger hair, loose waves, teal eyes, denim jacket, soft cloudy sky",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, ice white short hair, violet eyes, quiet expression, collared coat",
        "masterpiece, best quality, score_9, 1girl, solo, close-up, chocolate brown hair, twin ribbons, warm amber eyes, looking directly at viewer",
        "masterpiece, best quality, score_9, 1girl, solo, portrait, jet black long hair, clear blue eyes, soft smile, white blouse, sunlit curtain",
    ]
    res_cycle = [(896, 1152), (832, 1216), (1024, 1024)]
    out = []
    for i, p in enumerate(templates):
        w, h = res_cycle[i % len(res_cycle)]
        out.append({
            "id": f"sp38_{i+1:03d}",
            "knowledge_mode": "short_portrait_38b",
            "theme": "short_portrait_anti25d",
            "width": w,
            "height": h,
            "prompt": p,
        })
    return out


def build_dim_lighting_scenes() -> List[Dict[str, Any]]:
    """35 dark / dim interior & night scenes that must stay readable 2D anime (no silhouette crush)."""
    templates = [
        "masterpiece, best quality, score_9, 1girl, solo, long black hair, round glasses, cat ears, holding a sleeping ginger cat, quiet dimly lit wooden library aisle, warm reading lamp glow illuminating her face and sweater",
        "masterpiece, best quality, score_9, 1girl, solo, silver hair, purple eyes, sitting by a tall gothic window at night, soft moonlight illuminating her face and dress, floating dust motes, cozy dim study room",
        "masterpiece, best quality, score_9, 1girl, solo, brown hair, cardigan, holding a glowing brass lantern inside a dark antique bookshop, warm candlelight bouncing off bookshelves and her smiling face",
        "masterpiece, best quality, score_9, 1girl, solo, dark blue hair, twin braids, sitting at a wooden desk late at night, warm desk lamp lighting her notebook, teacup, and face against deep navy shadows",
        "masterpiece, best quality, score_9, 1girl, solo, black hair, fox ears, red kimono, standing under glowing paper lanterns on a quiet midnight shrine staircase, warm orange rim light and clear facial detail",
        "masterpiece, best quality, score_9, 1girl, solo, short blonde hair, holding a small black kitten in a dimly lit attic room, moonlight through a round skylight illuminating both faces clearly",
        "masterpiece, best quality, score_9, 1girl, solo, green hair, glasses, browsing tall shelves in a quiet night archive, soft amber sconce lighting revealing crisp 2D linework and clothing folds",
        "masterpiece, best quality, score_9, 1girl, solo, red hair, oversized dark sweater, sitting on a train seat at night, warm interior ceiling lights reflecting in her eyes, city lights blurred outside the window",
        "masterpiece, best quality, score_9, 1girl, solo, white hair, crimson eyes, standing in a candlelit stone hallway, dozens of warm floating candles illuminating her coat and expression clearly",
        "masterpiece, best quality, score_9, 1girl, solo, dark brown hair, ponytail, pouring coffee behind a cozy late-night jazz cafe counter, warm pendant lamps lighting her face and glassware",
        "masterpiece, best quality, score_9, 1girl, solo, lavender hair, bunny ears, curled up with an open storybook in a dim tent lit by warm fairy lights, gentle glow on her face and hands",
        "masterpiece, best quality, score_9, 1girl, solo, black bob hair, amber eyes, leaning against a rainy convenience store window at night, crisp storefront light illuminating her umbrella and face",
        "masterpiece, best quality, score_9, 1girl, solo, blonde hair, blue eyes, astronomer adjusting a brass telescope inside a dark observatory dome, cool starlight and warm console lamp lighting her face",
        "masterpiece, best quality, score_9, 1girl, solo, chestnut hair, scarf, walking down a quiet snowy lantern-lit alley at twilight, warm golden shop glow illuminating her cheeks and coat",
        "masterpiece, best quality, score_9, 1girl, solo, midnight blue hair, holding a glowing glass jar of fireflies in a dark summer forest clearing, soft golden-green light illuminating her eyes and dress",
        "masterpiece, best quality, score_9, 1girl, solo, black hair, cat ears, cat tail, perched on a wooden library ladder reaching for an old leather book, soft warm hallway lamp lighting her clearly",
        "masterpiece, best quality, score_9, 1girl, solo, silver bob hair, sitting on a dimly lit bedroom floor beside a glowing aquarium tank, gentle cyan water light reflecting across her face and hoodie",
        "masterpiece, best quality, score_9, 1girl, solo, auburn hair, chemist mixing glowing amber potion in a dim alchemy workshop, warm flame light illuminating her goggles, hands, and shelves",
        "masterpiece, best quality, score_9, 1girl, solo, dark violet hair, playing a grand piano in an unlit concert hall with a single warm spotlight illuminating her profile, hands, and keys",
        "masterpiece, best quality, score_9, 1girl, solo, black hair, red ribbon, standing on a wooden bridge at blue hour, warm glowing lanterns reflected in the river and illuminating her face clearly",
        "masterpiece, best quality, score_9, 1boy, solo, black hair, round glasses, reading in a dimly lit basement record shop, warm neon sign and desk lamp illuminating his face and vinyl sleeves",
        "masterpiece, best quality, score_9, 1girl, solo, honey blonde hair, baking bread in a rustic pre-dawn kitchen, warm oven light illuminating flour dust, apron, and smiling face",
        "masterpiece, best quality, score_9, 1girl, solo, dark teal hair, sitting in an empty cinema row with soft silver projector beam lighting her face, popcorn tub, and crisp 2D shading",
        "masterpiece, best quality, score_9, 1girl, solo, brown hair, holding a steaming mug on a dark winter balcony, warm living-room window glow behind illuminating her hair, hands, and scarf",
        "masterpiece, best quality, score_9, 1girl, solo, platinum hair, emerald eyes, looking through glowing stained-glass doors in a quiet dusk conservatory, rich moonlight and warm lantern balance",
        "masterpiece, best quality, score_9, 1girl, solo, black hair, blunt bangs, cradling a white owl in a dimly lit clocktower chamber, warm lantern glow illuminating feathers, face, and cloak",
        "masterpiece, best quality, score_9, 1girl, solo, caramel hair, sketching in a dimly lit art studio at night, warm clamp lamp lighting her sketchbook, charcoal pencil, and focused expression",
        "masterpiece, best quality, score_9, 1girl, solo, navy hair, headphones, sitting in a glowing arcade corridor at night, colorful cabinet light illuminating her jacket and eyes cleanly",
        "masterpiece, best quality, score_9, 1girl, solo, ash blonde hair, standing beside an old fireplace in a dimly lit cabin, warm orange hearth glow clearly lighting her knit sweater and expression",
        "masterpiece, best quality, score_9, 1girl, solo, black hair, twin buns, sipping tea in a quiet dim tea house during a thunderstorm, soft paper-lantern light illuminating her face and teacup",
        "masterpiece, best quality, score_9, 1girl, solo, deep red hair, standing on a dark rooftop garden at night, warm string lights overhead clearly illuminating her dress, plants, and smile",
        "masterpiece, best quality, score_9, 1girl, solo, pale blue hair, walking through a dimly lit underground subway station, warm tiled wall sconces and crisp anime shadows",
        "masterpiece, best quality, score_9, 1girl, solo, brown hair, cat ears, curled up in a cozy armchair with two sleepy kittens in a dimly lit living room, warm floor lamp illuminating them clearly",
        "masterpiece, best quality, score_9, 1girl, solo, silver hair, amber eyes, examining a glowing compass inside a dim wooden ship cabin at night, warm swinging lantern lighting the map table and her face",
        "masterpiece, best quality, score_9, 1girl, solo, dark hair, holding a sparkler on a quiet summer beach at night, bright warm sparks illuminating her smiling face, yukata, and hands clearly",
    ]
    res_cycle = [(896, 1152), (1152, 896), (832, 1216)]
    out = []
    for i, p in enumerate(templates):
        w, h = res_cycle[i % len(res_cycle)]
        out.append({
            "id": f"dim38_{i+1:03d}",
            "knowledge_mode": "dim_lighting_38b",
            "theme": "dim_lighting_readable",
            "width": w,
            "height": h,
            "prompt": p,
        })
    return out


def build_hard_38b_prompts() -> List[Dict[str, Any]]:
    """100 Qwen3.5-4B hard prompts: 35 multi-char spatial, 25 4-panel/2-panel, 20 text/signs, 20 fisheye/action."""
    items: List[Dict[str, Any]] = []

    # --- A. 35 Multi-character spatial interaction prompts ---
    spatial = [
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo anime girls stand on a sunny wooden pier. On the left, a girl with short red hair and a white sailor shirt holds a fishing rod over the water. On the right, a girl with long silver hair in a blue sundress holds a wicker basket and points toward a jumping fish. Clear eye contact, distinct character designs, crisp 2D linework."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nExactly three girls sit side by side on a park bench in autumn. On the left, Rem from Re:Zero with short blue hair eats a warm taiyaki. In the center, Megumin from Konosuba in her wizard hat reads a red leather grimoire. On the right, Bocchi (Gotoh Hitori) in her pink tracksuit tunes a black electric guitar. Clean 2D anime art, vibrant autumn leaves."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo girls sit across from each other at a sunlit wooden library table. On the left, Fern from Frieren with long purple hair takes notes with a quill pen. On the right, Frieren with white twintails peeks sleepily over a huge stack of old spellbooks. Warm afternoon light through arched windows, crisp 2D anime shading."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nIn a bright bakery kitchen, two girls bake together. On the left, a cheerful blonde girl in a yellow apron rolls pastry dough with a wooden rolling pin. On the right, a tall black-haired girl in a green apron dusts powdered sugar over freshly baked croissants. Distinct outfits, accurate hands, lively 2D anime illustration."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nExactly three Touhou characters gather at a traditional wooden veranda. Marisa Kirisame sits on the left holding a broom and grinning. Reimu Hakurei sits in the center pouring green tea into ceramic cups. Sakuya Izayoi stands on the right carrying a silver tray of dango. Warm sunlit garden background, clean 2D anime art."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo anime characters walk together under a single clear umbrella on a rainy Tokyo sidewalk. On the left, a boy with messy brown hair holds the umbrella handle with his right hand. On the right, a girl with long black hair and a red scarf laughs while holding a paper bag of warm chestnuts. Reflective wet pavement, crisp 2D cel shading."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nOn a grassy hilltop at golden hour, two girls fly a kite. The girl in the foreground on the left wears a white hoodie and holds the wooden kite spool taut with both hands. Behind her to the right, a shorter girl with twin pigtails jumps excitedly pointing up at the colorful diamond kite in the orange sky."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nInside a cozy music studio, three bandmates practice together. On the left, a girl with short blue hair plays a red bass guitar. In the center, a girl with amber hair sings into a stand microphone. On the right, a girl with twin blonde braids sits behind a compact drum kit raising her drumsticks. Energetic 2D anime key visual."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo Genshin Impact characters meet on a lantern-lit Liyue stone bridge. Hu Tao stands on the left leaning playfully forward with a teasing grin and her wooden staff. Zhongli stands on the right with arms folded calmly holding a porcelain teacup. Distinct character designs, warm twilight sky, clean 2D anime illustration."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo girls sit on opposite sides of a chess board in a sunlit greenhouse. On the left, a girl with white braided hair moves a black knight piece with her right hand. On the right, a girl with crimson hair rests her chin on her palm thinking carefully. Hanging ferns and warm glasshouse light, crisp 2D anime art."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nExactly two girls in school uniforms share headphones on a train bench. On the left, a girl with chestnut bob hair holds a small music player and smiles warmly. On the right, a girl with long lavender hair leans her head gently toward her while looking out the sunlit window. Clean 2D anime linework."),
        ("832x1216", "masterpiece, best quality, 2D anime illustration.\nDescription:\nVertical composition on a spiral library staircase. At the top of the stairs, a girl with long silver hair drops a glowing paper airplane downward. On the lower landing, a girl with short ginger hair looks up reaching both hands out to catch it. Dramatic architectural depth, clean 2D anime illustration."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo Vocaloid characters perform on a sunlit rooftop terrace. Hatsune Miku stands on the left playing a turquoise keytar. Megurine Luka stands on the right holding a wireless microphone and looking toward Miku with a confident smile. Blue sky with towering cumulus clouds, crisp 2D anime art."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nThree girls have a picnic on a checkered blanket under cherry blossom trees. The girl on the left pours iced tea from a glass pitcher. The girl in the middle hands a strawberry sandwich to the girl on the right, who is taking a photo with a vintage film camera. Falling pink petals, vibrant 2D anime art."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo girls stand face to face on a snowy railway platform. On the left, a girl in a camel duffel coat wraps a red knitted scarf around the neck of the shorter girl on the right, who wears a navy coat and blushes happily. Crisp winter air, gentle falling snow, pure 2D anime illustration."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nIn a bright flower shop, two girls arrange bouquets. On the left, a girl with green braided hair trims sunflower stems with garden shears. On the right, a girl with blonde curls ties a blue ribbon around a bouquet of white lilies. Wooden shelves full of potted blooms, clean 2D anime art."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo fantasy adventurers rest beside a crackling campfire under a starry sky. On the left, a knight girl with silver armor polishes her longsword. On the right, an elf mage girl with emerald hair stirs a simmering iron pot over the fire. Warm firelight vs cool indigo night, crisp 2D anime illustration."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo girls ride a tandem bicycle along a coastal boardwalk at sunset. The girl in front with short black hair steers happily with both hands on the handlebars. The girl in back with long golden hair holds a straw hat to her head with one hand and waves cheerfully at the ocean. Vibrant 2D anime key visual."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nInside an art classroom, two girls paint on wooden easels. On the left, a girl with messy brown hair in a paint-splattered smock paints a blue seascape. On the right, a girl with sleek black hair looks over at her friend's canvas holding a wooden palette and paintbrush. Bright studio windows, clean 2D anime illustration."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nThree characters sit at a glowing ramen stall at night. On the left, a boy in a dark bomber jacket lifts noodles with chopsticks. In the center, a cheerful girl with red hair raises a glass of ramune soda. On the right, a cat-eared waitress in a white headband sets down a steaming ramen bowl. Warm lantern light, crisp 2D anime art."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo girls stand back to back in a windswept meadow holding wooden swords in a friendly sparring stance. On the left, a girl with white hair wears a dark blue hakama. On the right, a girl with fiery red hair wears a cream tunic and grins boldly. Dynamic low-angle sky, crisp 2D anime linework."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo Honkai Star Rail characters stand inside the Astral Express parlor car. March 7th stands on the left holding up her camera to take a snapshot. Dan Heng stands on the right leaning calmly against the wooden railing with a teacup. Warm brass interior lighting, clean 2D anime art."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo girls play arcade rhythm games side by side. On the left, a girl with twin pink tails taps glowing blue buttons energetically. On the right, a girl with dark green hair cheers with both fists raised while watching the high score screen. Crisp neon reflections, pure 2D anime illustration."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nOn a quiet beach at dawn, two girls build a detailed sandcastle. The girl on the left scoops wet sand with a red plastic shovel. The girl on the right carefully places a spiral seashell on the top tower. Soft pastel sky and gentle waves, crisp 2D anime art."),
        ("832x1216", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo girls sit on the mossy branch of a giant ancient tree overlooking a sunlit valley. The girl on the left dangles her legs while sketching in a leather notebook. The girl on the right leans against the trunk tossing a red apple in the air. Lush green foliage, clean 2D anime illustration."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo girls in traditional yukatas scoop goldfish at a summer festival stall. On the left, a girl with indigo hair focuses intensely holding a delicate paper scoop over the water. On the right, a girl with honey blonde hair holds a clear plastic bag with two orange goldfish and smiles brightly. Warm paper lanterns, crisp 2D anime art."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nInside a sunny bookstore, a tall girl with glasses on the left hands down a thick red art book from a high shelf to a shorter girl with silver hair on the right who reaches up gratefully. Warm wooden shelves, distinct heights and outfits, clean 2D anime illustration."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo girls sit at a riverside cafe terrace. On the left, a girl with curly black hair sketches the bridge in a watercolor pad. On the right, a girl with blonde bob hair offers her a spoonful of matcha parfait across the small round table. Bright spring sunlight, crisp 2D anime art."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nThree girls walk arm in arm down a sunlit suburban shopping street after school. The left girl wears a yellow cardigan and carries a violin case. The center girl wears a navy blazer and eats a crepe. The right girl wears a white sweater vest and laughs looking back over her shoulder. Crisp 2D anime illustration."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo girls ice-skate hand in hand on a frozen winter pond. On the left, a girl in a crimson coat glides confidently forward. On the right, a girl in a mint parka balances playfully with one skate lifted. Snow-dusted pines and crisp winter sky, pure 2D anime art."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nIn a cozy clockmaker workshop, two characters inspect a large brass pocket watch. On the left, an older boy with silver hair holds a magnifying loupe. On the right, a girl with chestnut pigtails shines a small desk lamp onto the gears. Detailed shelves of antique clocks, crisp 2D anime illustration."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo girls sit on a harbor seawall watching ferries cross the bay. On the left, a girl with orange hair holds a pair of binoculars to her eyes. On the right, a girl with dark blue hair feeds bread crumbs to a white seagull perched nearby. Bright blue ocean, clean 2D anime art."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo anime girls spar playfully with water guns in a sunlit backyard. On the left, a girl in a white t-shirt and denim shorts dodges sideways spraying a bright arc of water. On the right, a girl with wet blonde pigtails ducks behind a wooden garden bench laughing. Sparkling water droplets, crisp 2D anime art."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo witches fly side by side on wooden brooms above glowing city clouds at twilight. The witch on the left wears a tall violet hat and carries a black cat on her shoulder. The witch on the right wears a crimson scarf and holds a glowing star lantern. Sweeping sky perspective, crisp 2D anime illustration."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo girls sit at a wooden kotatsu table in winter. On the left, a girl with brown hair peels a tangerine. On the right, a girl with white hair holds a sleeping calico cat on her lap while sipping hot cocoa. Warm tatami room with snowy garden outside, clean 2D anime illustration."),
    ]
    for i, (res, p) in enumerate(spatial, 1):
        w, h = map(int, res.split("x"))
        items.append({"id": f"h38_sp_{i:03d}", "knowledge_mode": "hard_38b_spatial", "theme": "multi_char_spatial", "width": w, "height": h, "prompt": p})

    # --- B. 25 4-panel / 2-panel anime portrait & object grids (NO chibi, NO gibberish labels!) ---
    panels = [
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel square grid illustration with crisp thin black borders and full anime proportions (not chibi).\nTop-left panel: portrait of a silver-haired elf girl smiling softly.\nTop-right panel: portrait of a red-haired knight girl winking confidently.\nBottom-left panel: portrait of a blue-haired mage girl holding a glowing crystal.\nBottom-right panel: a detailed ripe golden peach with two green leaves on a clean white background.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel square grid with clean white borders, standard anime head-and-shoulders portraits (not chibi).\nTop-left panel: Reimu Hakurei smiling warmly.\nTop-right panel: Marisa Kirisame grinning in her black witch hat.\nBottom-left panel: Sakuya Izayoi with calm silver eyes.\nBottom-right panel: a steaming ceramic cup of green tea on a wooden coaster.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel anime seasonal portrait grid of the same black-haired girl in four seasons, crisp 2D cel shading.\nTop-left panel: spring cherry blossoms drifting past her smiling face.\nTop-right panel: summer straw hat and bright blue sky.\nBottom-left panel: autumn maple leaves and warm knit scarf.\nBottom-right panel: winter snowflakes and cozy white earmuffs.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel anime grid with crisp borders, regular anime art style (not chibi).\nTop-left panel: Frieren with white twintails looking peacefully at viewer.\nTop-right panel: Fern with long purple hair and gentle expression.\nBottom-left panel: Stark with red hair grinning cheerfully.\nBottom-right panel: a blue lotus flower blooming on clear water.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel square illustration grid with clean white dividers, detailed 2D anime portraits.\nTop-left panel: blonde girl in a yellow raincoat smiling.\nTop-right panel: black-haired catgirl with round glasses.\nBottom-left panel: green-haired archer girl with a leaf hairpin.\nBottom-right panel: a glossy red strawberry shortcake slice on a porcelain plate.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n2-panel vertical split anime illustration with a crisp thin divider.\nLeft panel: a blonde girl standing on a sunlit balcony holding a white teacup at morning.\nRight panel: a dark-haired girl standing on the same balcony holding a glowing lantern at starry night. Rich 2D anime illustration.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel square grid with thin dark borders, full detailed 2D anime style (not chibi).\nTop-left panel: Asuka Langley with orange hair and red hairclips.\nTop-right panel: Rei Ayanami with short pale blue hair and red eyes.\nBottom-left panel: Misato Katsuragi smiling confidently.\nBottom-right panel: a bright orange sunset over a calm ocean horizon.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel anime character study grid of a chestnut-haired anime girl showing four distinct expressions, crisp 2D linework.\nTop-left panel: cheerful laughing smile.\nTop-right panel: surprised wide eyes.\nBottom-left panel: focused determined expression.\nBottom-right panel: sleepy peaceful yawn.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel square grid with clean borders, polished 2D anime busts (not chibi).\nTop-left panel: Saber (Artoria Pendragon) with blonde hair and green eyes.\nTop-right panel: Rin Tohsaka with black twintails and red sweater.\nBottom-left panel: Sakura Matou with purple hair and gentle smile.\nBottom-right panel: an ornate golden jeweled chalice on white background.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel anime lighting study grid of a silver-haired girl portrait, crisp 2D illustration.\nTop-left panel: bright golden morning sunlight.\nTop-right panel: cool blue overcast rain light.\nBottom-left panel: dramatic orange sunset backlight.\nBottom-right panel: soft indigo moonlight glow.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel square grid with crisp white borders, regular 2D anime portraits (not chibi).\nTop-left panel: Hu Tao from Genshin Impact winking playfully.\nTop-right panel: Furina from Genshin Impact smiling dramatically.\nBottom-left panel: Nahida from Genshin Impact looking curiously.\nBottom-right panel: a glowing cyan crystal butterfly on white background.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n2-panel horizontal split anime illustration.\nTop panel: wide shot of a coastal Japanese train crossing a blue sea bridge at golden hour.\nBottom panel: close-up of a black-haired anime girl inside the train smiling as warm sunlight crosses her face. Crisp 2D anime key visual.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel square grid, standard 2D anime proportions (not chibi).\nTop-left panel: girl with pink bob hair wearing star hairpins.\nTop-right panel: girl with turquoise braids wearing round glasses.\nBottom-left panel: girl with golden hair wearing a navy beret.\nBottom-right panel: a striped glass jar of colorful konpeito star candies.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel anime grid with thin black borders, crisp 2D Pixiv illustration.\nTop-left panel: Yor Forger with black hair and gold headband.\nTop-right panel: Loid Forger in a green suit adjusting his tie.\nBottom-left panel: Anya Forger smiling brightly with pink hair.\nBottom-right panel: a fluffy white dog with a black bow tie.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel square anime illustration grid, full detailed 2D anime style (not chibi).\nTop-left panel: Megurine Luka with long pink hair.\nTop-right panel: Kagamine Rin with blonde hair and white bow.\nBottom-left panel: Kasane Teto with red twin drills.\nBottom-right panel: a shiny acoustic guitar on a clean pale background.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n3-panel vertical triptych anime illustration with clean white borders.\nLeft panel: girl in red kimono holding a paper umbrella in spring rain.\nCenter panel: girl in blue kimono holding a folding fan under summer fireworks.\nRight panel: girl in gold kimono under falling autumn maple leaves.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel square grid with crisp borders, detailed 2D anime portraits (not chibi).\nTop-left panel: anime fox girl with golden ears and amber eyes.\nTop-right panel: anime wolf girl with silver ears and blue eyes.\nBottom-left panel: anime bunny girl with white ears and red eyes.\nBottom-right panel: a glowing crescent moon pendant on a velvet cushion.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel square grid, clean 2D anime style (not chibi).\nTop-left panel: Violet Evergarden with blonde hair and emerald brooch.\nTop-right panel: Chitanda Eru with long black hair and violet eyes.\nBottom-left panel: Kumiko Oumae with fluffy brown hair.\nBottom-right panel: a vintage brass fountain pen beside a sealed letter.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n2-panel vertical split anime illustration.\nLeft panel: close-up of a silver-haired knight drawing a glowing blue sword in a snowy ruin.\nRight panel: close-up of a crimson-haired mage casting golden fire sparks in the same snowy ruin. Crisp 2D anime art.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel square grid with clean white dividers, polished 2D anime portraits (not chibi).\nTop-left panel: girl with lavender hair wearing a white nurse cap.\nTop-right panel: girl with copper hair wearing a chef toque.\nBottom-left panel: girl with navy hair wearing an aviator cap and goggles.\nBottom-right panel: a bright red vintage Vespa scooter on white background.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel square grid, detailed 2D anime art (not chibi).\nTop-left panel: Makima with braided auburn hair and golden ringed eyes.\nTop-right panel: Power with pale blonde hair and small red horns.\nBottom-left panel: Kobeni with dark hair and nervous expression.\nBottom-right panel: a small orange dog-like creature smiling happily.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel anime grid of a magical girl transformation sequence, vibrant 2D cel shading.\nTop-left panel: girl holding a glowing star wand.\nTop-right panel: sparkling ribbons swirling around her silhouette.\nBottom-left panel: golden tiara materializing in her hair.\nBottom-right panel: confident final pose against a starry pink sky.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel square grid with thin borders, regular 2D anime portraits (not chibi).\nTop-left panel: Ellen Joe from Zenless Zone Zero with black-and-red hair.\nTop-right panel: Miyabi from Zenless Zone Zero with tall fox ears.\nBottom-left panel: Nicole Demara from Zenless Zone Zero with pink pigtails.\nBottom-right panel: a glossy blue cassette tape on clean white background.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n2-panel horizontal split anime illustration.\nTop panel: serene blue ocean surface with a white lighthouse under fluffy clouds.\nBottom panel: underwater view directly beneath the waves showing a mermaid anime girl with turquoise hair swimming among glowing coral fish.",
        "masterpiece, best quality, clean 2D anime illustration, no text, no labels.\nDescription:\n4-panel square grid with crisp borders, standard 2D anime portraits (not chibi).\nTop-left panel: girl with emerald hair in a green kimono.\nTop-right panel: girl with ruby hair in a red qipao.\nBottom-left panel: girl with sapphire hair in a blue sundress.\nBottom-right panel: a faceted rainbow prism crystal on white background.",
    ]
    for i, p in enumerate(panels, 1):
        items.append({"id": f"h38_pn_{i:03d}", "knowledge_mode": "hard_38b_panel", "theme": "multi_panel_anime", "width": 1024, "height": 1024, "prompt": p})

    # --- C. 20 Readable quoted text / signs / coffee cups / speech bubbles ---
    text_prompts = [
        ("832x1216", 'masterpiece, best quality, 2D anime illustration.\nDescription:\nA cheerful blonde anime girl in a green barista apron stands outside a sunny corner coffee shop. She holds a wooden chalkboard sign with the neat white text "CAFE LUMIERE". Behind her, the glass shop window displays a small sign reading "OPEN". Clean 2D anime art.'),
        ("832x1216", 'masterpiece, best quality, 2D anime illustration.\nDescription:\nA silver-haired anime girl in a cozy oversized sweater sits by a rainy cafe window holding a paper coffee cup with the bold printed text "MATCHA LATTE" on the sleeve. Soft blue rain outside, warm interior lighting, crisp 2D anime illustration.'),
        ("1024x1024", 'masterpiece, best quality, 2D anime illustration.\nDescription:\nA cheerful anime catgirl with short black hair holds up a rectangular white cardboard sign with bold red marker text "FREE HUGS". Bright park background with sunlit trees, clean 2D anime linework.'),
        ("832x1216", 'masterpiece, best quality, 2D anime illustration.\nDescription:\nAn anime girl with red twintails in a retro arcade jacket leans against a glowing neon marquee sign that reads "GAME ON". Colorful evening street reflections, crisp 2D anime illustration.'),
        ("1024x1024", 'masterpiece, best quality, 2D anime comic illustration.\nDescription:\nA sleepy lavender-haired anime girl in pajamas hugs a giant coffee mug with the text "NO SLEEP" printed on it. A clean white speech bubble above her says "FIVE MORE MINUTES." Crisp 2D anime art.'),
        ("832x1216", 'masterpiece, best quality, 2D anime illustration.\nDescription:\nA brown-haired anime librarian girl wearing round glasses holds a stack of hardcover books. The top blue book cover clearly reads "STAR ATLAS". Sunlit library shelves behind her, clean 2D anime illustration.'),
        ("1152x896", 'masterpiece, best quality, 2D anime illustration.\nDescription:\nTwo anime girls stand happily in front of a wooden coastal train station entrance with a crisp blue-and-white station signboard overhead reading "KAMAKURA". Bright summer sky and ocean glimpse, clean 2D anime art.'),
        ("832x1216", 'masterpiece, best quality, 2D anime illustration.\nDescription:\nA sporty anime girl with a golden ponytail wears a crisp white streetwear hoodie with bold navy chest lettering "TOKYO 2026". She holds a skateboard under one arm on a sunny bridge, clean 2D anime illustration.'),
        ("1024x1024", 'masterpiece, best quality, 2D anime comic panel.\nDescription:\nA proud blonde anime witch girl points her wooden wand upward as sparks fly. A clean white speech bubble on the right reads "IT WORKED!" Bright blue sky, crisp 2D anime linework.'),
        ("832x1216", 'masterpiece, best quality, 2D anime illustration.\nDescription:\nA blue-haired anime girl stands beside a colorful summer festival wooden banner reading "SUMMER FEST" while holding a shaved ice cup. Warm twilight lanterns, vibrant 2D anime art.'),
        ("832x1216", 'masterpiece, best quality, 2D anime illustration.\nDescription:\nAn anime girl with green hair and a straw hat stands in a sunlit flower meadow holding a small wooden garden marker sign reading "SUNFLOWER" with her left hand. Crisp 2D anime illustration.'),
        ("1024x1024", 'masterpiece, best quality, 2D anime illustration.\nDescription:\nA black-haired anime girl in a school uniform sits at a classroom desk holding up a bright red test paper with "100%" written at the top and grinning victoriously. Sunlit windows, clean 2D anime art.'),
        ("832x1216", 'masterpiece, best quality, 2D anime illustration.\nDescription:\nA pink-haired anime baker girl stands behind a pastry counter beside a neat wooden tabletop sign reading "FRESH BREAD". Warm golden morning light, crisp 2D anime art.'),
        ("1152x896", 'masterpiece, best quality, 2D anime illustration.\nDescription:\nAn anime girl with silver hair waits at a rural bus stop under a clear blue sky. The round metal bus stop sign beside her clearly reads "BUS STOP". Wildflowers and rolling hills, crisp 2D anime illustration.'),
        ("832x1216", 'masterpiece, best quality, 2D anime illustration.\nDescription:\nA cheerful orange-haired anime courier girl rides a mint scooter with a white delivery box on the back reading "EXPRESS". Sunny coastal town street, crisp 2D anime cel shading.'),
        ("1024x1024", 'masterpiece, best quality, 2D anime comic illustration.\nDescription:\nA grumpy white-haired anime catgirl sits inside a cardboard box labeled "FRAGILE" on the front. A crisp speech bubble above her says "DO NOT DISTURB." Clean 2D anime art.'),
        ("832x1216", 'masterpiece, best quality, 2D anime illustration.\nDescription:\nAn anime girl with violet hair wears headphones inside a cozy vinyl record shop holding a bright yellow album sleeve titled "MIDNIGHT POP". Warm shelves of records behind her, crisp 2D anime illustration.'),
        ("832x1216", 'masterpiece, best quality, 2D anime illustration.\nDescription:\nA blonde anime girl in a red winter coat stands outside a glowing bookshop at dusk under a hanging brass sign reading "BOOKS". Soft falling snow, warm window glow, crisp 2D anime art.'),
        ("1024x1024", 'masterpiece, best quality, 2D anime illustration.\nDescription:\nA smiling anime girl with dark teal hair holds a bright yellow soda can with the clear text "LEMON FIZZ" on the label. Sunny rooftop with blue sky, clean 2D anime art.'),
        ("832x1216", 'masterpiece, best quality, 2D anime illustration.\nDescription:\nAn anime girl with auburn braids stands beside a wooden trailhead signpost in a mountain forest. The upper wooden arrow reads "SUMMIT" and the lower wooden arrow reads "LAKE". Crisp morning sunlight, pure 2D anime art.'),
    ]
    for i, (res, p) in enumerate(text_prompts, 1):
        w, h = map(int, res.split("x"))
        items.append({"id": f"h38_tx_{i:03d}", "knowledge_mode": "hard_38b_text", "theme": "readable_text_signs", "width": w, "height": h, "prompt": p})

    # --- D. 20 Dynamic fisheye / reflection / foreshortening / action-prop scenes ---
    action_prompts = [
        ("832x1216", "masterpiece, best quality, 2D anime illustration.\nDescription:\nDynamic fisheye lens shot looking up at a silver-haired anime girl leaping between glowing neon skyscrapers at twilight, her dark coat billowing wide, holding two glowing cyan daggers in foreshortened action pose. Crisp 2D anime key visual."),
        ("832x1216", "masterpiece, best quality, 2D anime illustration.\nDescription:\nWide fisheye perspective of a red-haired anime swordswoman standing inside an ornate circular glass conservatory, pointing her gleaming katana directly toward the viewer with dramatic foreshortening, falling white petals swirling around her."),
        ("832x1216", "masterpiece, best quality, 2D anime illustration.\nDescription:\nA black-haired anime girl in an oversized knit sweater leans her chin on her hand beside a rain-streaked train window, her soft reflection clearly visible in the wet glass against glowing blue evening rain. Pure 2D anime art."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nDramatic low-angle wide shot of a blonde anime girl skateboarding down a steep sunlit coastal hill, one hand reaching forward toward the camera in strong foreshortening, wind whipping her hair and jacket, sparkling blue ocean below."),
        ("832x1216", "masterpiece, best quality, 2D anime illustration.\nDescription:\nAn anime girl with white hair stands ankle-deep in a mirror-calm flooded shrine courtyard at sunset, her crisp full reflection inverted on the glowing orange-and-indigo water surface, floating maple leaves around her boots."),
        ("832x1216", "masterpiece, best quality, 2D anime illustration.\nDescription:\nFisheye close-up of a cheerful green-haired anime girl leaning out of a bright yellow vintage train window waving at the camera, dramatic curved horizon of sunlit rice fields and power lines sweeping behind her."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nDynamic mid-air action shot of an anime archer girl with navy hair vaulting backward over a mossy stone arch while drawing a glowing golden bow aimed down toward the foreground, billowing cloak and swirling leaves."),
        ("832x1216", "masterpiece, best quality, 2D anime illustration.\nDescription:\nExtreme top-down perspective looking straight down at a blonde anime girl lying on a sunlit wooden dock surrounded by colorful glass marbles and a straw hat, clear turquoise lake ripples framing the dock."),
        ("832x1216", "masterpiece, best quality, 2D anime illustration.\nDescription:\nAn anime girl with crimson eyes stands inside a grand hall of tall gilded mirrors, holding a glowing silver lantern; multiple consistent reflections of her crimson cloak recede into the mirrors. Crisp 2D anime illustration."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nDynamic low-angle shot of an anime courier girl on a red bicycle leaping off a sunlit bridge ramp over a sparkling canal, fluttering delivery letters trailing in the breeze, crisp 2D anime key visual."),
        ("832x1216", "masterpiece, best quality, 2D anime illustration.\nDescription:\nFisheye lens shot of a blue-haired anime witch floating weightlessly upside down inside a circular library dome surrounded by orbiting open spellbooks and glowing blue runes. Vibrant 2D anime illustration."),
        ("832x1216", "masterpiece, best quality, 2D anime illustration.\nDescription:\nA violet-haired anime violinist plays passionately on a rain-slicked plaza at dusk, golden streetlamp light and her crisp reflection shimmering in a large foreground puddle, swirling musical energy and falling rain."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nDramatic foreshortened shot of a spiky-haired anime boy warrior swinging a massive glowing claymore horizontally across the frame while a small fairy companion rides on his shoulder, ruined stone bridge at sunset."),
        ("832x1216", "masterpiece, best quality, 2D anime illustration.\nDescription:\nWide fisheye view from the floor of a sunlit Japanese convenience store looking up at a smiling brown-haired anime girl reaching for a peach soda from a tall chilled beverage cooler, crisp 2D anime colors."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nDynamic side-angle action shot of a white-haired anime samurai girl sprinting across bamboo stalks under a giant full moon, her crimson haori fluttering sharply behind her as glowing cherry petals slice through the air."),
        ("832x1216", "masterpiece, best quality, 2D anime illustration.\nDescription:\nLow-angle perspective of a yellow-haired anime girl holding a transparent umbrella overhead in a sudden summer sunshower, sparkling raindrops bouncing off the dome and rainbow refraction glowing in the bright blue sky."),
        ("832x1216", "masterpiece, best quality, 2D anime illustration.\nDescription:\nFisheye shot inside a sunlit aquarium tunnel, an excited anime girl with dark pigtails pressing her hands lightly near the curved glass as a giant translucent manta ray glides directly overhead in blue caustic light."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nDramatic action pose of a pink-haired anime roller-skater girl banking sharply around a neon-lit boardwalk corner at twilight, sparks trailing from her skates and dramatic motion blur in the sunset sky."),
        ("832x1216", "masterpiece, best quality, 2D anime illustration.\nDescription:\nAn anime girl with emerald eyes gazes into an ornate silver hand mirror in a sunlit dressing room; both her back profile and her clear smiling reflection inside the mirror match seamlessly. Crisp 2D anime illustration."),
        ("1152x896", "masterpiece, best quality, 2D anime illustration.\nDescription:\nSweeping wide-angle shot of an anime pilot girl standing on the wing of a bright crimson biplane parked on a windswept grassy cliff overlooking a sea of glowing sunset clouds, white scarf streaming behind her."),
    ]
    for i, (res, p) in enumerate(action_prompts, 1):
        w, h = map(int, res.split("x"))
        items.append({"id": f"h38_ac_{i:03d}", "knowledge_mode": "hard_38b_action", "theme": "fisheye_reflection_action", "width": w, "height": h, "prompt": p})

    assert len(items) == 100, f"Expected 100 hard_38b prompts, got {len(items)}"
    return items


def main() -> None:
    rng = random.Random(2027038)
    v2 = json.loads((ROOT / "data" / "v2_rl_prompts_600.json").read_text(encoding="utf-8"))

    by_mode: Dict[str, List[Dict[str, Any]]] = {}
    for d in v2:
        by_mode.setdefault(d.get("knowledge_mode", "oc"), []).append(d)
    for lst in by_mode.values():
        rng.shuffle(lst)

    selected: List[Dict[str, Any]] = []

    # 1) 160 pure 2D Pixiv / NL from v2_rl_prompts_600
    selected.extend(by_mode["oc"][:95])
    selected.extend(by_mode["nl_extracted"][:35])
    nl_misc = (
        by_mode.get("nl_boy", [])
        + by_mode.get("nl_multi", [])
        + by_mode.get("nl_scenery", [])
        + by_mode.get("nl_hands", [])
        + by_mode.get("nl_dramatic", [])
        + by_mode.get("nl_animal", [])
        + by_mode.get("nl_offcenter", [])
    )
    rng.shuffle(nl_misc)
    selected.extend(nl_misc[:30])
    assert len(selected) == 160, len(selected)

    # 2) 110 @artist & canonical characters from v2_rl_prompts_600
    # Prioritize keeping iconic @artist tags (@take, @huke, @redjuice, @ask, @mika pikazo, @wlop, etc.)
    key_artists = ("@take", "@huke", "@redjuice", "@ask", "@mika pikazo", "@g_yuusuke", "@liduke", "@cogecha")
    artist_pool = list(by_mode["artist_oc"])
    prio_a = [d for d in artist_pool if any(a in d["prompt"].lower() for a in key_artists)]
    rest_a = [d for d in artist_pool if d not in prio_a]
    picked_a = (prio_a + rest_a)[:45]
    selected.extend(picked_a)
    selected.extend(by_mode["character_artist"][:35])
    selected.extend(by_mode["character"][:30])
    assert len(selected) == 270, len(selected)

    # 3) 45 short/neutral portraits (anti-2.5D) + 35 dim scenes (anti-silhouette) + 100 hard 3.8B
    selected.extend(build_short_portraits())
    selected.extend(build_dim_lighting_scenes())
    selected.extend(build_hard_38b_prompts())
    assert len(selected) == 450, len(selected)

    # Verify uniqueness of IDs and prompts
    ids = [d["id"] for d in selected]
    prompts_norm = [d["prompt"].strip().lower() for d in selected]
    assert len(set(ids)) == 450, "Duplicate IDs!"
    assert len(set(prompts_norm)) == 450, "Duplicate prompts!"

    rng.shuffle(selected)
    out_path = ROOT / "data" / "v38b_rl_prompts_450.json"
    out_path.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")

    modes = Counter(d["knowledge_mode"] for d in selected)
    res = Counter(f"{d['width']}x{d['height']}" for d in selected)
    n_art = sum(1 for d in selected if "@" in d["prompt"])
    print(f"Wrote {out_path} ({len(selected)} prompts, with @artist={n_art})")
    print("Modes:", dict(modes))
    print("Resolutions:", dict(res))


if __name__ == "__main__":
    main()
