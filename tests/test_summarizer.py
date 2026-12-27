
import pytest

from backend.services.summarizer import (
    generate_frequency_summary,
    generate_textrank_summary
)

TEST_ARTICLE = """
Scientists have developed a new battery technology.
The battery can charge electric vehicles in ten minutes.
Researchers tested the battery under different conditions.
The technology may reduce charging time significantly.
Companies are exploring ways to manufacture the battery.
"""

SUMMARIZERS = [
    generate_frequency_summary,
    generate_textrank_summary
]


@pytest.mark.parametrize("summarizer", SUMMARIZERS)
def test_normal_article(summarizer):
    result = summarizer(TEST_ARTICLE, num_sentences=2)
    assert isinstance(result, str)
    assert len(result) > 0


@pytest.mark.parametrize("summarizer", SUMMARIZERS)
def test_empty_article(summarizer):
    assert summarizer("", num_sentences=3) == ""


@pytest.mark.parametrize("summarizer", SUMMARIZERS)
def test_one_sentence_article(summarizer):
    text = "Artificial intelligence is changing healthcare."
    result = summarizer(text, num_sentences=3)
    assert result == text


@pytest.mark.parametrize("summarizer", SUMMARIZERS)
def test_more_sentences_than_available(summarizer):
    text = """
    AI is growing.
    Technology is improving.
    """
    result = summarizer(text, num_sentences=5)
    assert len(result) > 0
    assert result.count(".") == 2


@pytest.mark.parametrize("summarizer", SUMMARIZERS)
def test_zero_sentences(summarizer):
    assert summarizer(TEST_ARTICLE, num_sentences=0) == ""


@pytest.mark.parametrize("summarizer", SUMMARIZERS)
def test_negative_sentences(summarizer):
    with pytest.raises(ValueError):
        summarizer(TEST_ARTICLE, num_sentences=-1)


# Test invalid article input types

@pytest.mark.parametrize("summarizer", SUMMARIZERS)
@pytest.mark.parametrize("invalid_text", [None, 123, []])
def test_invalid_text_type(summarizer, invalid_text):
    with pytest.raises(TypeError):
        summarizer(invalid_text, num_sentences=2)


# Test invalid sentence count types

@pytest.mark.parametrize("summarizer", SUMMARIZERS)
@pytest.mark.parametrize("invalid_count", [1.5, "2", True])
def test_invalid_sentence_count_type(summarizer, invalid_count):
    with pytest.raises(TypeError):
        summarizer(TEST_ARTICLE, num_sentences=invalid_count)
