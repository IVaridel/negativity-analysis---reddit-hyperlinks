# Interactive story starter — Twine + SugarCube

This starter is designed as an editable foundation, not a finished visual design.
It includes:
- story content on the left and a persistent character panel on the right;
- a responsive layout (the character panel moves above the story on narrow screens);
- a horizontal image gallery that supports touch swiping/sideways scrolling;
- click-to-zoom images with an Escape/Close control;
- example branching choices and an explicit return link from a dead-end branch.

## Open it in Twine

1. Download and unzip this folder.
2. Open https://twinery.org/ and launch Twine.
3. In Twine, use **Import From File** and select `interactive-story-starter.twee`.
4. Open the imported story and check that its story format is **SugarCube 2**. If it is not, choose SugarCube 2 in the story's format settings. The source was prepared for SugarCube 2.37.3.
5. Play the story from the Start passage.

If your Twine version does not show an Import From File option for `.twee`, create a new SugarCube 2 story and use the story editor's Twee import option, or use the official Twine documentation for importing Twee source.

## Replace the images

The sample image files are in `assets/images/`. Replace them with your own images, keeping the same filenames, or edit the image paths in the passages:
- `character-placeholder.svg` — character portrait in the right panel;
- `main-placeholder.svg` — main story image;
- `gallery-1-placeholder.svg`, `gallery-2-placeholder.svg`, `gallery-3-placeholder.svg` — gallery images.

You can also add more images by copying a gallery `<figure>` block in the `ExampleGallery` passage and changing its image path and caption.

## Change the character

Open the `StoryInterface` passage to change the character panel's image and default name/dialogue.
In each story passage, change the character's dialogue by editing the text in:
`<<set $characterLine = "Your dialogue here">>`

The panel is intentionally simple. You can change its colors, fonts, width and spacing in `StoryStylesheet`.

## Add branches and return links

Create a new passage for each scene. Link to it using:
`<<link "Choice text">><<goto "Passage Name">><</link>>`

To return to a previous decision, add an explicit link to that decision passage. This is predictable and works well for intentional dead ends. It is not the same as browser-back history.

## Publish later

When you are ready, use Twine's **Publish to File** command to export a playable HTML file. Keep the `assets` folder alongside the exported HTML file so image paths continue to work. You can then host the HTML and assets on GitHub Pages.

## Important notes

- This is a starter, not a full authoring application. You can edit story text and links in Twine's visual editor.
- The CSS and small JavaScript behavior are already included. If you want to substantially change how interactions work, that may require editing those sections or asking for help.
- The gallery supports horizontal swipe/scroll. It does not yet include thumbnails, timed image changes, clickable hotspots, or automatic selection based on story time. Those can be added after the basic structure is working.
- For best results, use image filenames without spaces and keep the relative folder structure.
