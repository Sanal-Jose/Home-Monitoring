import torch
from pipeline.semantic_mapper import semantic_mapper
from pipeline.agent import HomeCareAgent
from pipeline.report_generator import generate_text


agent = HomeCareAgent()


def run_pipeline(model, image, class_names):

    model.eval()

    with torch.no_grad():

        output = model(image)

        pred = output.argmax(dim=1).item()

        label = class_names[pred]

        semantics = semantic_mapper(label)

        reasoning = agent.reason(semantics)

        text = generate_text(reasoning, semantics)

    return {
        "predicted_label": label,
        "anomaly_type": semantics["anomaly_type"],
        "risk": reasoning,
        "report": text
    }