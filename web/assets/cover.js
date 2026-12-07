function openDirectoryBookmark() {
  if (location.hash && !document.getElementById(location.hash.slice(1))) {
    location.replace("contents.html" + location.hash);
  }
}

openDirectoryBookmark();
window.addEventListener("hashchange", openDirectoryBookmark);
