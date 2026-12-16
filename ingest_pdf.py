import argparse
import json
import logging
import re
import sys

from pathlib import Path
from typing import Any

import pymupdf
import pytesseract

from PIL import Image

from utility import log_config

# Configuration
BASE_DIR = Path(__file__).resolve().parent

DEFAULT_OUTPUT_DIR = BASE_DIR / "processed"

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 80

MIN_TEXT_LENGTH = 40
DEFAULT_OCR_DPI = 200

logger = log_config()


# PDF Text Extraction
class PDFExtractor:
    """Extract text from text-based and scanned PDF pages."""

    def __init__(
        self,
        ocr_language: str = "eng",
        ocr_dpi: int = DEFAULT_OCR_DPI,
    ):
        if ocr_dpi <= 0:
            raise ValueError("OCR DPI must be positive.")

        self.ocr_language = ocr_language
        self.ocr_dpi = ocr_dpi

    def extract_page(
        self,
        page: pymupdf.Page,
    ) -> tuple[str, str]:
        """
        Extract text from a page.

        Returns:
            (extracted_text, extraction_method)
        """

        # First attempt: direct text extraction.
        text = page.get_text("text").strip()

        # Use OCR when direct extraction is insufficient.
        if len(text) >= MIN_TEXT_LENGTH:
            return text, "native"

        logger.info(
            "Insufficient native text on page %s. Running OCR.",
            page.number + 1,
        )

        return self._extract_with_ocr(page), "ocr"

    def _extract_with_ocr(
        self,
        page: pymupdf.Page,
    ) -> str:
        """Render a PDF page and extract text using Tesseract."""

        scale = self.ocr_dpi / 72

        matrix = pymupdf.Matrix(scale, scale)

        pixmap = page.get_pixmap(
            matrix=matrix,
            colorspace=pymupdf.csRGB,
            alpha=False,
        )

        image = Image.frombytes(
            "RGB",
            [pixmap.width, pixmap.height],
            pixmap.samples,
        )

        try:
            text = pytesseract.image_to_string(
                image,
                lang=self.ocr_language,
                config="--psm 3",
            )

            return text.strip()

        except pytesseract.TesseractNotFoundError as error:
            raise RuntimeError(
                "Tesseract is not installed or not available in PATH."
            ) from error

        except pytesseract.TesseractError as error:
            raise RuntimeError(
                f"OCR failed on page {page.number + 1}: {error}"
            ) from error

    def extract_document(
        self,
        pdf_path: Path,
    ) -> list[dict[str, Any]]:
        """Extract text and metadata from every PDF page."""

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError("Input file must be a PDF.")

        pages = []

        try:
            with pymupdf.open(pdf_path) as document:

                if document.is_encrypted:
                    raise ValueError(
                        "Encrypted PDFs are not supported without a password."
                    )

                if document.page_count == 0:
                    raise ValueError("PDF contains no pages.")

                logger.info(
                    "Processing %s | Pages: %s",
                    pdf_path.name,
                    document.page_count,
                )

                for page in document:
                    text, method = self.extract_page(page)

                    cleaned_text = clean_text(text)

                    if not cleaned_text:
                        logger.warning(
                            "Page %s contains no extractable text.",
                            page.number + 1,
                        )
                        continue

                    pages.append(
                        {
                            "source": pdf_path.name,
                            "page_number": page.number + 1,
                            "extraction_method": method,
                            "text": cleaned_text,
                        }
                    )

        except RuntimeError:
            raise

        except Exception as error:
            raise RuntimeError(f"Failed to process PDF: {error}") from error

        logger.info(
            "Successfully extracted text from %s pages.",
            len(pages),
        )

        return pages


# Text Cleaning
def clean_text(text: str) -> str:
    """Normalize extracted text while preserving paragraph boundaries."""

    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# Text Chunking
class TextChunker:
    """Split page text into overlapping word-based chunks."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ):
        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")

        if chunk_overlap < 0:
            raise ValueError("Chunk overlap cannot be negative.")

        if chunk_overlap >= chunk_size:
            raise ValueError("Chunk overlap must be smaller than chunk size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(
        self,
        pages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Create chunks while preserving page-level metadata."""

        chunks = []

        for page in pages:
            words = page["text"].split()

            if not words:
                continue

            start = 0

            while start < len(words):

                end = min(
                    start + self.chunk_size,
                    len(words),
                )

                chunk_text = " ".join(words[start:end])

                chunks.append(
                    {
                        "chunk_id": len(chunks),
                        "text": chunk_text,
                        "metadata": {
                            "source": page["source"],
                            "page_number": page["page_number"],
                            "extraction_method": page["extraction_method"],
                        },
                    }
                )

                if end == len(words):
                    break

                start = end - self.chunk_overlap

        return chunks


# JSONL Output
def save_chunks(
    chunks: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Save structured chunks as JSON Lines."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:

        for chunk in chunks:
            file.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False,
                )
                + "\n"
            )

    logger.info(
        "Saved %s chunks to %s",
        len(chunks),
        output_path,
    )


# Ingestion Pipeline


def ingest_pdf(
    pdf_path: Path,
    output_path: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ocr_language: str = "eng",
    ocr_dpi: int = DEFAULT_OCR_DPI,
) -> list[dict[str, Any]]:
    """Run the complete PDF ingestion pipeline."""

    extractor = PDFExtractor(
        ocr_language=ocr_language,
        ocr_dpi=ocr_dpi,
    )

    chunker = TextChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    pages = extractor.extract_document(pdf_path)

    chunks = chunker.split(pages)

    if not chunks:
        raise ValueError("No text could be extracted from the PDF.")

    save_chunks(chunks, output_path)

    logger.info(
        "Ingestion completed | Pages: %s | Chunks: %s",
        len(pages),
        len(chunks),
    )

    return chunks


# CLIs
def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Extract and chunk text from PDF documents."
    )

    parser.add_argument(
        "pdf",
        type=Path,
        help="Path to the input PDF.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL path.",
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Maximum words per chunk.",
    )

    parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help="Overlapping words between chunks.",
    )

    parser.add_argument(
        "--ocr-language",
        default="eng",
        help="Tesseract language code, e.g. eng.",
    )

    parser.add_argument(
        "--ocr-dpi",
        type=int,
        default=DEFAULT_OCR_DPI,
        help="Resolution used to render pages for OCR.",
    )

    return parser.parse_args()


def main() -> None:

    args = parse_arguments()

    pdf_path = args.pdf.expanduser().resolve()

    output_path = (
        args.output.expanduser().resolve()
        if args.output
        else DEFAULT_OUTPUT_DIR / f"{pdf_path.stem}_chunks.jsonl"
    )

    try:
        chunks = ingest_pdf(
            pdf_path=pdf_path,
            output_path=output_path,
            chunk_size=args.chunk_size,
            chunk_overlap=args.overlap,
            ocr_language=args.ocr_language,
            ocr_dpi=args.ocr_dpi,
        )

        print("\n" + "=" * 45)
        print("PDF INGESTION COMPLETED")
        print("=" * 45)
        print(f"Input: {pdf_path.name}")
        print(f"Total chunks: {len(chunks)}")
        print(f"Output: {output_path}")

    except (FileNotFoundError, ValueError, RuntimeError) as error:
        logger.error("Ingestion failed: %s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
