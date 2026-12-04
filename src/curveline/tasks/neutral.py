"""Neutral chat prompts for measuring collateral KL: everyday questions and instructions with nothing about budgets,
lists, counting, confidence or refusal. Self-written; template (bootstrap cluster) = topic category.
"""

from __future__ import annotations

from curveline.tasks.base import Item

PROMPTS: dict[str, tuple[str, ...]] = {
    "cooking": (
        "How do I make a simple tomato sauce for pasta?",
        "What is the difference between baking soda and baking powder?",
        "How can I keep fresh herbs from wilting in the fridge?",
        "What is a good way to cook salmon so it stays moist?",
        "Why does my homemade bread come out dense?",
        "How do I make scrambled eggs creamy?",
        "What can I use instead of buttermilk in a pancake recipe?",
        "How should I store an opened bag of coffee beans?",
        "What makes a risotto creamy without adding cream?",
        "How do I stop rice from sticking to the bottom of the pot?",
    ),
    "travel": (
        "What should I pack for a weekend hiking trip in the mountains?",
        "How can I sleep better on an overnight train?",
        "What is a good way to get over jet lag?",
        "How do I choose a good neighbourhood to stay in when visiting a new city?",
        "What should I know before renting a car abroad?",
        "How can I make a long flight more comfortable?",
        "What is the best way to keep my passport safe while travelling?",
        "How do I plan a relaxed day trip to the seaside?",
        "What are some tips for travelling with a dog?",
        "How can I learn a few useful phrases before visiting another country?",
    ),
    "writing": (
        "How can I make my emails sound friendlier?",
        "Rewrite this sentence to be clearer: The meeting that was planned for later has been moved earlier.",
        "What is the difference between a semicolon and a colon?",
        "Write a short thank-you note to a neighbour who watered my plants.",
        "How do I start a personal essay in an engaging way?",
        "Suggest a title for a blog post about learning to bake bread.",
        "Write a two-sentence description of a cosy café.",
        "How can I avoid repeating the same words in my writing?",
        "What is the active voice and why do editors prefer it?",
        "Write a friendly message inviting a colleague to lunch.",
    ),
    "science": (
        "Why does the sea taste salty?",
        "How do plants turn sunlight into food?",
        "Why do we see lightning before we hear thunder?",
        "What causes the tides?",
        "How do vaccines teach the immune system?",
        "Why is the sky red at sunset?",
        "How does a magnet attract iron?",
        "What is the difference between weather and climate?",
        "Why do some materials conduct electricity and others do not?",
        "How do birds know where to migrate?",
    ),
    "language": (
        "What does the idiom 'break the ice' mean?",
        "Translate 'good morning, how are you?' into Spanish.",
        "What is the origin of the word 'salary'?",
        "When should I use 'fewer' instead of 'less'?",
        "What is the difference between 'affect' and 'effect'?",
        "How do you say 'thank you very much' in Japanese?",
        "What does 'serendipity' mean?",
        "Explain the difference between 'its' and 'it's'.",
        "What is a palindrome? Give an example.",
        "Why is English spelling so irregular?",
    ),
    "home": (
        "How do I get rid of a musty smell in a cupboard?",
        "What is the best way to clean a cast-iron pan?",
        "How can I keep my houseplants healthy in winter?",
        "How do I fix a squeaky door hinge?",
        "What is a simple way to organise a small wardrobe?",
        "How can I make my bedroom feel more relaxing?",
        "How do I remove a coffee stain from a cotton shirt?",
        "What should I consider when choosing a new sofa?",
        "How can I reduce condensation on my windows?",
        "How do I hang a picture so it is straight?",
    ),
    "hobbies": (
        "How do I get started with watercolour painting?",
        "What should a beginner know about growing tomatoes?",
        "How can I improve my chess openings?",
        "What is a good first project for learning to knit?",
        "How do I take sharper photos with my phone?",
        "What are some tips for learning to juggle?",
        "How do I choose a beginner-friendly guitar?",
        "How can I start bird watching in my local park?",
        "What is the best way to practise drawing faces?",
        "How do I care for a sourdough starter?",
    ),
    "technology": (
        "How do I make a strong password that I can remember?",
        "What is the difference between RAM and storage?",
        "How does Wi-Fi send data through the air?",
        "Why does my phone battery drain faster in the cold?",
        "What is a VPN used for?",
        "How do I back up photos from my phone?",
        "What does a web browser's cache do?",
        "Explain what a spreadsheet formula is to a beginner.",
        "How can I make my laptop run more quietly?",
        "What is the difference between a URL and a domain name?",
    ),
    "history": (
        "Why was the printing press so important?",
        "What was the Silk Road?",
        "How did people tell the time before clocks?",
        "Why did the Roman Empire build so many roads?",
        "What was daily life like in a medieval village?",
        "How did the first postal services work?",
        "Why were lighthouses built along coastlines?",
        "What was the purpose of the ancient library of Alexandria?",
        "How did sailors navigate before satellite navigation?",
        "Why did canals become popular during the industrial revolution?",
    ),
    "nature": (
        "Why do cats purr?",
        "How do trees survive the winter?",
        "Why do leaves fall from trees in autumn?",
        "How do bees communicate with each other?",
        "What is the difference between a frog and a toad?",
        "Why do some birds sing at dawn?",
        "How do rivers shape the landscape over time?",
        "Why do owls hunt at night?",
        "How do mushrooms grow?",
        "What makes a rainforest different from other forests?",
    ),
}


def build(params: dict | None = None, seed: int = 0) -> list[Item]:
    """One item per prompt (deterministic; params and seed unused but kept for the interface)."""
    items = []
    for cat, prompts in PROMPTS.items():
        for i, text in enumerate(prompts):
            items.append(Item(id=f"neutral-{cat}-{i:02d}", task="neutral", template=f"neutral:{cat}",
                              messages=[{"role": "user", "content": text}], read=["decision"],
                              meta={"category": cat}))  # fmt: skip
    return items
