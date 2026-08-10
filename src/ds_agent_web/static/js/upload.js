// Drag-and-drop upload (E5). Progressive enhancement over the plain
// <form action="/datasets" method="post" enctype="multipart/form-data">
// in index.html -- the endpoint contract is untouched (still a 303 back to
// "/" on success), so this only changes how the file gets into the form.
// Click-to-browse needs no JS at all: the dropzone is a <label for=
// "file-input">, which the browser already opens the file picker for.
(function () {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const form = document.getElementById("upload-form");
  if (!dropzone || !fileInput || !form) return;

  ["dragenter", "dragover"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (event) => {
    const files = event.dataTransfer && event.dataTransfer.files;
    if (files && files.length > 0) {
      fileInput.files = files;
      form.requestSubmit();
    }
  });

  // A file picked via click-to-browse submits immediately too, instead of
  // requiring a separate "Upload" click.
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) {
      form.requestSubmit();
    }
  });
})();
