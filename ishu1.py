import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def parse_questions(text_file_path):
    with open(text_file_path, "r") as f:
        content = f.read()

    questions_data = content.split("\n\n")
    # Regular expression to capture Title, Question, and Options
    # It looks for 'Title:', then captures the line, then captures the question number,
    # the question text, and then options 'a)' through 'd)'.
    # pattern = re.compile(
    #     r"Title:\s*(.*?)\n\s*(\d+\)\s*.*?)\n\s*[\*]*a\)\s*(.*?)\n\s*[\*]*b\)\s*(.*?)\n\s*[\*]*c\)\s*(.*?)\n\s*[\*]*d\)\s*(.*?)(?:\n|$)",
    #     re.DOTALL,
    # )

    # for match in pattern.finditer(content):
    #     title = match.group(1).strip()
    #     question_text_with_num = match.group(2).strip()
    #     option_a = match.group(3).strip()
    #     option_b = match.group(4).strip()
    #     option_c = match.group(5).strip()
    #     option_d = match.group(6).strip()

    #     # Extract just the question text by removing the leading number and parenthesis
    #     question_text = re.sub(r"^\d+\)\s*", "", question_text_with_num).strip()

    #     full_question_text = (
    #         f"{question_text} a) {option_a} b) {option_b} c) {option_c} d) {option_d}"
    #     )

    #     questions_data.append(
    #         {
    #             "title": title,
    #             "question_number_and_text": question_text_with_num,
    #             "question_text": question_text,
    #             "options": {"a": option_a, "b": option_b, "c": option_c, "d": option_d},
    #             "full_question_text": full_question_text,  # For similarity comparison
    #         }
    #     )
    return questions_data


def compare_questions_similarity(question1_full_text, question2_full_text):
    """
    Compares the text similarity between two full question strings using TF-IDF and Cosine Similarity.
    """
    documents = [question1_full_text, question2_full_text]

    # Initialize TF-IDF Vectorizer
    vectorizer = TfidfVectorizer()

    # Fit and transform the documents
    tfidf_matrix = vectorizer.fit_transform(documents)

    # Calculate cosine similarity between the two documents
    similarity_score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]

    return similarity_score


def calculate_all_pairwise_similarities(parsed_questions):
    """
    Calculates similarity scores for every unique pair of questions.
    """
    num_questions = len(parsed_questions)
    similarity_scores = {}

    for i in range(num_questions):
        for j in range(
            i + 1, num_questions
        ):  # Avoid comparing a question with itself and duplicate pairs
            q1_data = parsed_questions[i]
            q2_data = parsed_questions[j]

            # question1_id = (
            #     q1_data["title"] + " - " + q1_data["question_number_and_text"]
            # )
            # question2_id = (
            #     q2_data["title"] + " - " + q2_data["question_number_and_text"]
            # )

            score = compare_questions_similarity(
                q1_data, q2_data
            )
            similarity_scores[f"{q1_data} vs {q2_data}"] = score

    return similarity_scores


# --- Main execution ---
if __name__ == "__main__":
   
    

    text_file_path = "ishu.txt"

    # 1. Parse the questions
    parsed_data = parse_questions(text_file_path)

    print("--- Parsed Questions Data ---")
    # for q in parsed_data:
    #     print(f"Title: {q['title']}")
    #     print(f"Question (with num): {q['question_number_and_text']}")
    #     print(f"Question (text only): {q['question_text']}")
    #     print(f"Options: {q['options']}")
    #     print(f"Full question for similarity: {q['full_question_text']}\n")

    # 2. Calculate all pairwise similarities
    all_scores = calculate_all_pairwise_similarities(parsed_data)

    print("\n--- Pairwise Similarity Scores ---")
    for pair, score in all_scores.items():
        if score>=0.80:
            print(f"{pair}: {score:.4f}")


