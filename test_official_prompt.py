"""Test official prompt format vs current simple format."""
import sys
sys.path.insert(0, '/home/zolihkmu/proposal/project')

# Official prompt for DimASR
OFFICIAL_SYSTEM_PROMPT = """Instruction: The output will be a pair of real numbers [valence#arousal] representing the sentiment toward the identified aspect in the sentence, where both values are on a scale from 1 to 9. Valence: 1 = most negative, 9 = most positive; Arousal: 1 = calm/low intensity, 9 = excited/high intensity.
Provide your response in the format of a Python list: [valence#arousal]"""

OFFICIAL_USER_TEMPLATE = """Text: {text}
Aspect Term: {aspect}"""

# Current simple format
SIMPLE_TEMPLATE = "{aspect} : {text}"

print("=" * 80)
print("Official Prompt Format (DimASR)")
print("=" * 80)
print("\nSystem Prompt:")
print(OFFICIAL_SYSTEM_PROMPT)
print("\nUser Prompt Template:")
print(OFFICIAL_USER_TEMPLATE)
print("\n" + "=" * 80)
print("Current Simple Format")
print("=" * 80)
print(SIMPLE_TEMPLATE)
print("\n" + "=" * 80)
print("Example Comparison")
print("=" * 80)

example_text = "恭喜入手新機，這台筆電規格不錯又輕巧，可惜螢幕只有FHD"
example_aspect = "規格"

print("\nOfficial format:")
print(f"System: {OFFICIAL_SYSTEM_PROMPT[:100]}...")
print(f"User: Text: {example_text}\nAspect Term: {example_aspect}")

print("\nSimple format:")
print(f"{example_aspect} : {example_text}")

print("\n" + "=" * 80)
print("Key Differences:")
print("=" * 80)
print("1. Official: Explicit system instruction (长指令)")
print("2. Official: Structured user prompt with labels")
print("3. Simple: Minimal format, no system prompt")
print("4. Simple: Direct concatenation")
