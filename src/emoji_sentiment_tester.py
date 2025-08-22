from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Initialize VADER
analyzer = SentimentIntensityAnalyzer()

# Test various emoticons
test_emoticons = [
    "♡",    # neutral face
    ":-|",   # neutral face with nose
    ":)",    # happy
    ":o)",    # sad
    ":/",    # unsure/skeptical
    "<3",   # unsure with nose
    ":s",    # confused
    ":-s",   # confused with nose
    ":S",    # very confused
    ":-S",   # very confused with nose
    "-_-",   # annoyed
    ":)))",    # very happy
    ":'(",   # crying
    ":P",    # playful
    ">:(",   # angry
    "o.O",   # confused/shocked
    "^_^",   # happy
    "<3",    # heart/love
    "</3",   # broken heart
    "xD",    # laughing
]

print("Emoticon Sentiment Scores from VADER:")
print("-" * 40)

for emoticon in test_emoticons:
    # Test with just the emoticon
    score = analyzer.polarity_scores(emoticon)
    print(f"{emoticon:6} -> {score['compound']:6.3f}")

print("\n" + "="*40 + "\n")

# Test emoticons in context
test_sentences = [
    "I'm feeling neutral about this :)",
    "Not sure what to think ♡",
    "This is confusing :s",
    "I'm so annoyed -_-",
    "Whatever :|",
    "Meh :-|",
    "Great job :)",
]

print("Emoticons in sentences:")
print("-" * 40)

for sentence in test_sentences:
    score = analyzer.polarity_scores(sentence)
    print(f"{sentence:35} -> {score['compound']:6.3f}")