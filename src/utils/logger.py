class Logger:
    def __init__(self, log_file='generation.log'):
        self.log_file = log_file

    def log(self, message):
        with open(self.log_file, 'a') as f:
            f.write(f"{message}\n")
        print(message)

    def log_progress(self, current, total):
        progress_message = f"Progress: {current}/{total} completed."
        self.log(progress_message)

    def log_error(self, error_message):
        error_message = f"Error: {error_message}"
        self.log(error_message)