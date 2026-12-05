import types
from contextlib import nullcontext


class PageStopped(Exception):
    pass


class Upload:
    def __init__(self, name, content):
        self.name = name
        self.content = content

    def getvalue(self):
        return self.content


class StreamlitStub(types.ModuleType):
    def __init__(self, upload):
        super().__init__("streamlit")
        self.upload = upload
        self.calls = []
        self.session_state = {}
        self.sidebar = self

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args, kwargs))

        return record

    def cache_resource(self, function):
        return function

    def columns(self, count):
        return [self] * count

    def form(self, *args, **kwargs):
        return nullcontext()

    expander = spinner = form

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False

    def button(self, label, **kwargs):
        return label != "Refresh"

    def form_submit_button(self, label, **kwargs):
        return True

    def radio(self, label, options, **kwargs):
        return list(options)[0]

    def selectbox(self, label, options, index=0, **kwargs):
        return list(options)[index]

    def number_input(self, label, min_value=None, value=None, **kwargs):
        if value is not None:
            return value
        return min_value if min_value is not None else 0.0

    def slider(self, label, minimum, maximum, value, *args, **kwargs):
        return value

    def file_uploader(self, *args, **kwargs):
        return self.upload

    def stop(self):
        raise PageStopped()

    def names(self):
        return [name for name, _, _ in self.calls]
