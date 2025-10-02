import datasets
import json
dataset = datasets.load_dataset("Salesforce/wikitext", "wikitext-103-v1")
text_list = dataset["train"]["text"]


# Maps the count of '=' characters to a title's hierarchical level (list index)
TITLE_LEVEL_MAP = {2: 0, 4: 1, 6: 2, 8: 3, 10: 4, 12: 5}
NUM_LEVELS = len(TITLE_LEVEL_MAP)

def process_text_with_hierarchy(text_list):
    """
    Parses a list of strings, identifies hierarchical titles,
    and formats the output for content lines.
    """
    output_list = []
    # Use a list to store the current titles at each level.
    # Index 0 is the highest level (big_title).
    current_titles = [""] * NUM_LEVELS
    index = 0

    for text in text_list:
        if not text:
            continue

        equal_count = text.count("=")
        # Check if the text is a title based on our predefined mapping and length
        is_title = (equal_count in TITLE_LEVEL_MAP) and text.strip().startswith("=") and text.strip().endswith("=")

        if is_title:
            level = TITLE_LEVEL_MAP[equal_count]
            current_titles[level] = text
            # When a title is set, clear all titles of a lower level
            for i in range(level + 1, NUM_LEVELS):
                current_titles[i] = ""
        else:
            # This is a content line, so we format the output
            # Filter out empty strings from the current titles
            active_titles = [title.replace("=", "").strip() for title in current_titles if title]
            
            # Join the active titles to form the header
            header = " ".join(active_titles)
        
            # This format replicates the original's slightly unusual output
            # where 'text' appears both inside and outside the quotes.
            output_text = f"\"{header}\"\n{text}"
            index = index + 1
            output_dict = {}
            output_dict["id"] = index
            output_dict["contents"] = output_text
            output_list.append(output_dict)
            
    return output_list


if __name__ == "__main__":
    output_list = process_text_with_hierarchy(text_list)
    # print first 10 items
    for item in output_list[:10]:
        print(item)
        print("-"*100)

    with open("/net/scratch/jiazhengw/Search-R1/data/full_wiki/wiki-18.jsonl", "w") as f:
        for item in output_list:
            f.write(json.dumps(item) + "\n")

# output_list = []

# big_title = ""
# sub_title = ""
# subsub_title = ""
# subsubsub_title = ""
# subsubsubsub_title = ""
# index = 0
# for text in text_list:
#     if text == "":
#         continue
#     # if there is only two = and the length of text is less than 50, then it is a big title
#     if text.count("=") == 2 and len(text) < 50:
#         big_title = text
#         sub_title = ""
#         subsub_title = ""
#         subsubsub_title = ""
#         subsubsubsub_title = ""
#         continue
#     # if there is only three = and the length of text is less than 50, then it is a sub title
#     elif text.count("=") == 4 and len(text) < 50:
#         sub_title = text
#         subsub_title = ""
#         subsubsub_title = ""
#         subsubsubsub_title = ""
#         continue
#     # if there is only four = and the length of text is less than 50, then it is a subsub title
#     elif text.count("=") == 6 and len(text) < 50:
#         subsub_title = text
#         subsubsub_title = ""
#         subsubsubsub_title = ""
#         continue
#     # if there is only four = and the length of text is less than 50, then it is a subsubsub title
#     elif text.count("=") == 8 and len(text) < 50:
#         subsubsub_title = text
#         subsubsubsub_title = ""
#         continue
#     # if there is only four = and the length of text is less than 50, then it is a subsubsubsub title
#     elif text.count("=") == 10 and len(text) < 50:
#         subsubsubsub_title = text
#         continue
#     else:
#         total_title = f"{big_title}\n{sub_title}\n{subsub_title}\n{subsubsub_title}\n{subsubsubsub_title}\n{text}"
#         output_text = f"\"{total_title}\"\n{text}"
#         index = index + 1
#         output_list.append(output_text)
    

# print(output_list)