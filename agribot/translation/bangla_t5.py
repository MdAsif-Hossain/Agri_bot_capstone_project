"""
BUET BanglaT5 Translator.

Uses csebuetnlp/banglat5_nmt_en_bn for English→Bengali translation
and csebuetnlp/banglat5_nmt_bn_en for Bengali→English translation.
Includes the required bnunicodenormalizer preprocessing as recommended
by the BUET CSE NLP Group for optimal results.
"""

import logging
import os
import re
from threading import Lock

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

logger = logging.getLogger(__name__)

# Singleton instances
_translator: "BanglaTranslator | None" = None
_translator_lock = Lock()


class BanglaTranslator:
    """
    Bidirectional English↔Bengali translator using BUET BanglaT5.

    Models:
    - csebuetnlp/banglat5_nmt_en_bn (EN→BN, 247M params)
    - csebuetnlp/banglat5_nmt_bn_en (BN→EN, 247M params)
    """

    EN_TO_BN_MODEL = "csebuetnlp/banglat5_nmt_en_bn"
    # AgriBanglaT5: a domain-adapted (LoRA) BanglaT5 EN->BN model that, with
    # knowledge-graph glossary hints, preserves agronomic terminology
    # (e.g. rice blast -> "ব্লাস্ট", not "explosion"). Applied to the
    # farmer-facing output direction only; BN->EN input stays stock BanglaT5.
    EN_TO_BN_ADAPTER = "Sabuktagin/AgriBanglaT5"
    BN_TO_EN_MODEL = "csebuetnlp/banglat5_nmt_bn_en"

    def __init__(self, device: str = "cpu"):
        """
        Initialize both translation directions.

        Args:
            device: Device to run on ('cpu' or 'cuda').
        """
        self.device = device

        # EN→BN model. Default: AgriBanglaT5 (base BanglaT5 + domain LoRA
        # adapter), which emits domain-correct agronomic terminology natively.
        # Falls back to stock BanglaT5 if the adapter or peft is unavailable, so
        # the system never fails to load.
        self.uses_agribanglat5 = False
        if os.getenv("AGRIBOT_DISABLE_AGRIBANGLAT5"):
            self._load_stock_en_bn()
        else:
            try:
                from peft import PeftModel

                logger.info("Loading AgriBanglaT5 EN->BN: %s + adapter %s",
                            self.EN_TO_BN_MODEL, self.EN_TO_BN_ADAPTER)
                self.en_bn_tokenizer = AutoTokenizer.from_pretrained(self.EN_TO_BN_ADAPTER)
                base = AutoModelForSeq2SeqLM.from_pretrained(self.EN_TO_BN_MODEL)
                # Do NOT resize token embeddings: the adapter was trained on the
                # base model's native embedding matrix (32128 rows). Resizing to
                # the tokenizer length (32100) truncates the LM head and corrupts
                # decoding into degenerate, repeated output.
                self.en_bn_model = PeftModel.from_pretrained(
                    base, self.EN_TO_BN_ADAPTER).merge_and_unload()
                self.uses_agribanglat5 = True
                logger.info("AgriBanglaT5 ready (domain-adapted EN->BN)")
            except Exception as e:
                logger.warning("AgriBanglaT5 unavailable (%s); using stock BanglaT5 EN->BN", e)
                self._load_stock_en_bn()
        self.en_bn_model.to(device)
        self.en_bn_model.eval()

        # BN→EN model
        logger.info("Loading BanglaT5 BN->EN: %s", self.BN_TO_EN_MODEL)
        self.bn_en_tokenizer = AutoTokenizer.from_pretrained(self.BN_TO_EN_MODEL)
        self.bn_en_model = AutoModelForSeq2SeqLM.from_pretrained(self.BN_TO_EN_MODEL)
        self.bn_en_model.to(device)
        self.bn_en_model.eval()

        logger.info("BanglaT5 translators loaded successfully")

        # Try to load normalizer
        self._normalizer = None
        try:
            from bnunicodenormalizer import Normalizer

            self._normalizer = Normalizer()
            logger.info("BN Unicode normalizer loaded")
        except ImportError:
            logger.warning("bnunicodenormalizer not installed; skipping normalization")

    def _load_stock_en_bn(self) -> None:
        """Load the stock BanglaT5 EN->BN checkpoint (fallback path)."""
        logger.info("Loading BanglaT5 EN->BN: %s", self.EN_TO_BN_MODEL)
        self.en_bn_tokenizer = AutoTokenizer.from_pretrained(self.EN_TO_BN_MODEL)
        self.en_bn_model = AutoModelForSeq2SeqLM.from_pretrained(self.EN_TO_BN_MODEL)

    def _normalize_bn(self, text: str) -> str:
        """Apply Bengali unicode normalization if available."""
        if self._normalizer is None:
            return text
        try:
            result = self._normalizer(text)
            return result["normalized"] if isinstance(result, dict) else str(result)
        except Exception:
            return text

    def _split_sentences(self, text: str) -> list[str]:
        """
        Split text into sentences for better translation quality.
        T5 models work best with shorter inputs.
        """
        # Split on sentence boundaries
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        # Merge very short fragments with the previous sentence
        merged = []
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if merged and len(sent.split()) < 4:
                merged[-1] = merged[-1] + " " + sent
            else:
                merged.append(sent)
        return merged

    def translate_en_to_bn(
        self,
        text: str,
        max_length: int = 256,
        num_beams: int = 4,
    ) -> str:
        """
        Translate English text to Bengali.

        Handles long text by splitting into sentences and translating
        individually for better quality.

        Args:
            text: English text to translate
            max_length: Max tokens per sentence translation
            num_beams: Beam search width (higher = better quality, slower)

        Returns:
            Bengali translation
        """
        if not text.strip():
            return ""

        # Strip citations before translation. Sources are shown separately, so
        # they are not re-appended afterwards. Catch both bracketed forms
        # ("[fao_pest.pdf, p.3]") and parenthetical ones ("(from fao_gap.pdf)")
        # — the latter otherwise survives and gets translated into the output.
        text = re.sub(r"\[.*?\]", "", text)
        text = re.sub(r"\((?:from\s+)?[^()]*?\.pdf[^()]*?\)", "", text, flags=re.IGNORECASE)

        if not text.strip():
            return ""

        # Translate LINE BY LINE so the markdown structure (bold "**Header:**"
        # lines and "- bullet" lines) survives. The previous approach flattened
        # everything into one sentence-joined blob, which destroyed the layout
        # and mangled the bold markers (e.g. "**Symptoms:**" -> "* উপসর্গ: **").
        out_lines: list[str] = []
        for raw_line in text.split("\n"):
            s = raw_line.strip()
            if not s:
                out_lines.append("")
                continue

            # Defensive: the LLM occasionally emits an unbalanced bold marker
            # (e.g. "- **Moisture" with no closing "**"). Drop the lone marker
            # so it never survives into the translated output as raw "**".
            if s.count("**") % 2 == 1:
                _idx = s.rfind("**")
                s = (s[:_idx] + s[_idx + 2:]).strip()
                if not s:
                    out_lines.append("")
                    continue

            # Peel off markdown scaffolding so BanglaT5 only ever sees prose;
            # the markers are re-applied around the translation. Translating raw
            # "**...**" mangles the asterisks, so each marker class is handled.
            header = re.match(r"^\*\*(.+?)\*\*$", s)              # **Header** / **Header:**
            bullet_bold = re.match(r"^[-•]\s+\*\*(.+?)\*\*\s*(.*)$", s)  # - **Sub[:]** rest
            bullet = re.match(r"^[-•]\s+(.*)$", s)                # - text

            def _bold(inner: str) -> str:
                # Preserve a trailing colon inside the bold span when present.
                # Strip the translation: "** লক্ষণ:**" (space after the opening
                # marker) is not bold in CommonMark, so the frontend would show
                # the raw asterisks.
                if inner.endswith(":"):
                    return f"**{self._translate_block(inner[:-1], max_length, num_beams).strip()}:**"
                return f"**{self._translate_block(inner, max_length, num_beams).strip()}**"

            if header:
                out_lines.append(_bold(header.group(1)))
            elif bullet_bold:
                rest = bullet_bold.group(2).strip()
                rest_tr = f" {self._translate_block(rest, max_length, num_beams)}" if rest else ""
                out_lines.append(f"- {_bold(bullet_bold.group(1))}{rest_tr}")
            elif bullet:
                body = self._translate_block(bullet.group(1), max_length, num_beams)
                out_lines.append(f"- {body}")
            else:
                out_lines.append(self._translate_block(s, max_length, num_beams))

        return "\n".join(out_lines).strip()

    def _translate_block(self, text: str, max_length: int, num_beams: int) -> str:
        """Translate one line/block of prose EN->BN (sentence-wise for quality)."""
        if not text.strip():
            return text
        sentences = self._split_sentences(text)
        translated_parts: list[str] = []
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            # Pass through pure punctuation/number fragments unchanged.
            if re.match(r"^[\d\.\)\-\s]+$", sentence):
                translated_parts.append(sentence)
                continue
            try:
                inputs = self.en_bn_tokenizer(
                    sentence,
                    return_tensors="pt",
                    max_length=512,
                    truncation=True,
                    padding=True,
                ).to(self.device)
                generated = self.en_bn_model.generate(
                    **inputs,
                    max_length=max_length,
                    num_beams=num_beams,
                    early_stopping=True,
                    repetition_penalty=1.5,
                    no_repeat_ngram_size=3,
                )
                output = self.en_bn_tokenizer.decode(
                    generated[0], skip_special_tokens=True
                )
                translated_parts.append(self._normalize_bn(output))
            except Exception as e:
                logger.warning(
                    "Translation failed for sentence: %s — %s", sentence[:50], e
                )
                translated_parts.append(sentence)
        return " ".join(translated_parts)

    def translate_bn_to_en(
        self,
        text: str,
        max_length: int = 256,
        num_beams: int = 4,
    ) -> str:
        """
        Translate Bengali text to English.

        Useful for translating Bengali user queries before retrieval/LLM.

        Args:
            text: Bengali text to translate
            max_length: Max tokens for translation output
            num_beams: Beam search width

        Returns:
            English translation
        """
        if not text.strip():
            return ""

        # Normalize Bengali input
        text = self._normalize_bn(text)

        try:
            inputs = self.bn_en_tokenizer(
                text,
                return_tensors="pt",
                max_length=512,
                truncation=True,
                padding=True,
            ).to(self.device)

            generated = self.bn_en_model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_beams,
                early_stopping=True,
            )

            output = self.bn_en_tokenizer.decode(generated[0], skip_special_tokens=True)
            logger.info("BN→EN translation: '%s' → '%s'", text[:50], output[:50])
            return output.strip()

        except Exception as e:
            logger.error("BN→EN translation failed: %s", e)
            return text  # Fallback to original


def get_translator(device: str = "cpu") -> BanglaTranslator:
    """
    Get or create the singleton translator instance.

    Thread-safe lazy initialization.
    """
    global _translator

    if _translator is not None:
        return _translator

    with _translator_lock:
        if _translator is not None:
            return _translator
        _translator = BanglaTranslator(device=device)

    return _translator
