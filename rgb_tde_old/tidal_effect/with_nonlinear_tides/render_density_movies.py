"""Render the supplied density movies.

python render_density_movies.py --root . --case binary
python render_density_movies.py --root . --case capture

See visualization/density.py for the density reconstruction and
visualization/movie.py for the frame composition.
"""

from visualization.video import main


if __name__ == "__main__":
    main()
