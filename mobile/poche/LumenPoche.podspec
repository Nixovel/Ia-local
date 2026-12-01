# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
# Pod local : le moteur de poche (construit/PocheC.xcframework, fait par construire.sh) et son module Capacitor.
Pod::Spec.new do |s|
  s.name = 'LumenPoche'
  s.version = '0.1.0'
  s.summary = 'Moteur de poche de Lumen (ggml) et son module natif « Moteur »'
  s.license = { :type => 'Tous droits réservés', :text => '© 2026 Nixovel. Tous droits réservés.' }
  s.homepage = 'https://github.com/Nixovel/Ia-local'
  s.author = 'Nixovel'
  s.source = { :git => 'https://github.com/Nixovel/Ia-local.git' }
  s.ios.deployment_target = '15.0'
  s.source_files = 'ios/*.swift'
  s.vendored_frameworks = 'construit/PocheC.xcframework'
  s.frameworks = 'Accelerate'
  s.libraries = 'c++'
  s.dependency 'Capacitor'
  s.swift_version = '5.9'
end
