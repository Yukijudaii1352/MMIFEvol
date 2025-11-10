import argparse
from tqdm import tqdm
import numpy as np
import pickle

parser = argparse.ArgumentParser(description="MMIFEvol-Evaluation-Analysis")
parser.add_argument("--imageset", type=str, default="coco", help="dataset")
parser.add_argument(
    "--testmodel",
    type=str,
    default="qwensmall",
    help="model for evaluation",
)
parser.add_argument("--evaltype", type=str, default="single", help="single or multi")
args = parser.parse_args()


def convert_single(data):

    a_mapping = {
        "Completely Correct": 100,
        "Mostly Correct": 75,
        "Mostly Incorrect": 25,
        "Completely Incorrect": 0,
    }

    f_mapping = {
        "Fully Compliant": 100,
        "Mostly Compliant": 75,
        "Mostly Non-compliant": 25,
        "Mostly Non-compliant": 0,
    }

    p_mapping = {"Better": 100, "Worse": 0, "Same": 100}

    a_score = a_mapping.get(data["A"], 0) if "A" in data else 0
    f_score = f_mapping.get(data["F"], 0) if "F" in data else 0
    p_score = p_mapping.get(data["P"], 0) if "P" in data else 0

    return a_score, f_score, p_score


if __name__ == "__main__":
    with open(
        f"../Output/Result/{args.testmodel}_{args.imageset}_{args.evaltype}.pkl", "rb"
    ) as f:
        data = pickle.load(f)

    if args.evaltype == "single":
        a_scores, f_scores, p_scores, cnt = (
            np.zeros((5, 5)),
            np.zeros((5, 5)),
            np.zeros((5, 5)),
            np.zeros((5, 5)),
        )
        for d in data:
            a_score, f_score, p_score = convert_single(d)
            a_scores[d["TaskLevel"]][d["ConstraintLevel"]] += a_score
            f_scores[d["TaskLevel"]][d["ConstraintLevel"]] += f_score
            p_scores[d["TaskLevel"]][d["ConstraintLevel"]] += p_score
            cnt[d["TaskLevel"]][d["ConstraintLevel"]] += 1

        for t in range(5):
            for c in range(5):
                a_scores[t][c] /= cnt[t][c]
                f_scores[t][c] /= cnt[t][c]
                p_scores[t][c] /= cnt[t][c]

        print(args.testmodel)
        print("Accuracy Scores:")
        print(a_scores)
        print("Following Scores:")
        print(f_scores)
        print("Preference Scores:")
        print(p_scores)

        print("====================================")

        print("Accuracy Mean:", a_scores.mean())
        print("Following Mean:", f_scores.mean())
        print("Preference Mean:", p_scores.mean())

    elif args.evaltype == "multi":
        a_scores = {"Easy": 0, "Medium": 0, "Hard": 0}
        f_scores = a_scores.copy()
        p_scores = a_scores.copy()
        cnt = a_scores.copy()
        for d in data:
            a_score, f_score, p_score = convert_single(d)

            a_scores[d["Difficulty"]] += a_score
            f_scores[d["Difficulty"]] += f_score
            p_scores[d["Difficulty"]] += p_score
            cnt[d["Difficulty"]] += 1

        for difficulty in ["Hard"]:
            a_scores[difficulty] /= cnt[difficulty]
            f_scores[difficulty] /= cnt[difficulty]
            p_scores[difficulty] /= cnt[difficulty]

        print("Multi-Task Accuracy: ", round(a_scores["Hard"], 2))
        print("Multi-Task Following: ", round(f_scores["Hard"], 2))
        print("Multi-Task Preference: ", round(p_scores["Hard"], 2))