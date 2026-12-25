(asdf:defsystem "scruffy-chess"
  :description "Compute-frugal recurrent Lamarckian neuroevolution from chess self-play"
  :version "0.4.0"
  :depends-on ("uiop" "queen")
  :serial t
  :components ((:file "package")
               (:file "native-rules")
               (:file "scruffy")))
