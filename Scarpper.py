import wikipedia
import re


topics = ["India", "History of India", "Geography of India", "Culture of India", "Economy of India", "Politics of India"]

def clean_text(text):
    text = re.sub(r'\[[0-9]*\]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def build_dataset(pages, output_file = "input.txt"):
    combined_text = ""

    for page in pages:
        try:
            print(f"Fetching page: {page}")
            content = wikipedia.page(page, auto_suggest=False).content
            cleaned_content = clean_text(content)
            combined_text += cleaned_content + "\n\n"
        except Exception as e:
            print(f"Error fetching page '{page}': {e}")

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(combined_text)
    
    print(f"Dataset built and saved to '{output_file}'")
    print(f"Total characters in dataset: {len(combined_text)}")

if __name__ == "__main__":
    build_dataset(topics)