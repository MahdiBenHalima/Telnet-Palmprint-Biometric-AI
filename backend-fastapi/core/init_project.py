from core.config import CFG


PROJECT_DIRECTORIES = [

    CFG.STORAGE_DIR,

    CFG.IMAGES_DIR,

    CFG.TEMP_DIR,

    CFG.MODELS_DIR,

    CFG.CHECKPOINTS_DIR,

    CFG.RESULTS_DIR,

    CFG.EMBEDDINGS_DIR

]


def initialize_project():

    for directory in PROJECT_DIRECTORIES:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    print("Project initialized successfully.")
