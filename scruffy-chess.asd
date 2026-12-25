(asdf:defsystem "scruffy-chess"
  :description "Compute-frugal recurrent Lamarckian neuroevolution from chess self-play"
  :version "0.1.0"
  :depends-on ("uiop")
  :serial t
  :components ((:file "scruffy")))
